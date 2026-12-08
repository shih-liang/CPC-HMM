"""Matched decoder controls for the original paper; no HMM/CPCA refitting.

The current frame is the target for every window. History is t-W+1,...,t.
For each W, repeating t W times is the same-architecture control. This controls
the increase in decoder capacity, but is not a prospective prediction test:
the saved analytic CPC coefficients and HMM posteriors were estimated offline.
"""

from pathlib import Path
import argparse
import csv
import json
import os
import time
import numpy as np
import torch
from torch import nn


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Decoder(nn.Module):
    def __init__(self, width, window, active_slots):
        super().__init__()
        # Initialize exactly as a padded 400*W model, then remove its zero inputs.
        # Those weights never receive data gradients and do not affect predictions.
        self.net = nn.Sequential(
            nn.Linear(400 * window, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 12),
        )
        indices = np.concatenate([np.asarray(active_slots) + 400 * j for j in range(window)])
        w = self.net[0].weight[:, indices].detach().clone()
        b = self.net[0].bias.detach().clone()
        # Avoid consuming RNG state after initializing the full model.
        self.net[0].weight = nn.Parameter(w)
        self.net[0].bias = nn.Parameter(b)
        self.net[0].in_features = width * window

    def forward(self, x):
        return self.net(x)


def main(args):
    p, out = args.derivatives / "wave_rsn_revision_20260906", args.out
    out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(
        (Path(__file__).resolve().parents[2] / "analysis_pipeline/rank_protocol.json").read_text()
    )
    jobs = args.jobs.split(",")
    allowed = {f"{kind}_{w}" for kind in ["history", "repeat"] for w in [3, 5, 10, 20, 50]}
    allowed |= {"amplitude_1", "phase_1"}
    if not jobs or len(set(jobs)) != len(jobs) or not set(jobs) <= allowed:
        raise ValueError(
            "Choose unique history/repeat windows 3,5,10,20,50 or amplitude_1,phase_1."
        )
    # One-frame history/repeat and full-feature references reuse the selected
    # single-frame decoder; do not fit a different baseline for each panel.
    for job in jobs:
        if (out / job).exists():
            raise FileExistsError(f"Preserve existing fit or partial attempt: {out / job}")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device = args.device
    alpha = np.load(p / "data/hmm_alpha_robust_seed2.npy", mmap_mode="r")
    if alpha.ndim != 3 or alpha.shape[1:] != (1200, 12) or len(alpha) % 4 or len(alpha) == 0:
        raise ValueError("Expected HMM posteriors with shape (4*N,1200,12).")
    participants = len(alpha) // 4
    train = np.arange(participants) * 4
    val = train + 1
    test = np.sort(np.r_[train + 2, train + 3])
    frames = {
        "train": np.arange(100, 1100, 4),
        "validation": np.arange(100, 1100, 10),
        "test": np.arange(100, 1100),
    }
    ti = (train[:, None] * 1200 + frames["train"]).ravel()
    vi = (val[:, None] * 1200 + frames["validation"]).ravel()
    ei = (test[:, None] * 1200 + frames["test"]).ravel()
    masks = np.load(p / "revision_20260910/data/updated_consensus_masks.npz")
    np.testing.assert_array_equal(masks["test_scan_indices"], test)
    six = masks["fits6"].astype(bool)
    if six.shape != (2 * participants, 1000):
        raise ValueError("Consensus mask does not match evaluation scans.")
    for chunk in np.array_split(np.arange(len(alpha)), 101):
        a = np.asarray(alpha[chunk])
        if not np.isfinite(a).all() or (a < 0).any() or not np.allclose(a.sum(-1), 1, atol=1e-4):
            raise ValueError("Invalid HMM posterior probabilities.")
    truth = alpha[test, 100:1100].argmax(-1)
    y = torch.from_numpy(np.array(alpha).reshape(-1, 12)).to(device)
    raw = np.load(p / "data/cpca_scores_200.npy", mmap_mode="r")
    if raw.shape[:2] != alpha.shape[:2] or raw.shape[2] < 30 or not np.iscomplexobj(raw):
        raise ValueError("CPC scores must be complex and aligned with the HMM runs.")
    z = np.empty((len(alpha), 1200, 30), dtype=np.complex64)
    for ids in np.array_split(np.arange(len(alpha)), 101):
        z[ids] = raw[ids, :, :30]
        if not np.isfinite(z[ids]).all():
            raise ValueError("Non-finite CPC coefficients.")
    predictions_dir = args.predictions_dir or p / "data/single_frame_decoders/predictions"
    checkpoint = torch.load(
        predictions_dir / "complex_30_all_mse.pt", map_location="cpu", weights_only=False
    )
    if (
        checkpoint.get("window_frames") != 1
        or checkpoint.get("window_lags") != [0]
        or checkpoint.get("selection_rule") != "all_mse"
        or checkpoint.get("component_count") != 30
        or checkpoint.get("target") != "robust_seed2"
    ):
        raise ValueError("Reference checkpoint must be the single-frame CPC30 all-MSE decoder.")
    slots = np.r_[np.arange(30), 200 + np.arange(30)]
    for job in jobs:
        result = out / job
        result.mkdir(exist_ok=False)
        kind, wstr = job.split("_")
        window = int(wstr)
        started = time.time()
        if kind == "amplitude":
            data = np.abs(z)
            active = np.arange(30)
        elif kind == "phase":
            unit = z / np.maximum(np.abs(z), 1e-12)
            data = np.concatenate([unit.real, unit.imag], axis=2)
            active = slots
            del unit
        else:
            data = np.concatenate([z.real, z.imag], axis=2)
            active = slots
        width = data.shape[-1]
        if kind in ["history", "repeat"]:
            mean = np.asarray(checkpoint["feature_mean"])[slots]
            sd = np.asarray(checkpoint["feature_std"])[slots]
        else:
            training = np.asarray(data[train, 51:1100:5], dtype=np.float64)
            mean, sd = training.mean((0, 1)), training.std((0, 1))
            sd[sd < 1e-6] = 1
            del training
        data -= mean.astype("float32")
        data /= sd.astype("float32")
        x = torch.from_numpy(data.reshape(-1, width)).to(device)
        del data
        lags = (
            torch.arange(1 - window, 1, device=device)
            if kind == "history"
            else torch.zeros(window, device=device, dtype=torch.long)
        )
        best, logs = float("inf"), []
        for lr, wd in protocol["configuration_grid"]:
            torch.manual_seed(protocol["seed"])
            rng = np.random.default_rng(protocol["seed"])
            model = Decoder(width, window, active).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            local, bad = float("inf"), 0

            def forward(indices):
                ix = torch.as_tensor(indices, dtype=torch.long, device=device)
                return model(x[(ix[:, None] + lags).reshape(-1)].reshape(len(ix), -1)), y[ix]  # noqa: F821 - Bound before every call; deleted after evaluation.

            for epoch in range(1, protocol["maximum_epochs_per_configuration"] + 1):
                model.train()
                order = rng.permutation(ti)
                for start in range(0, len(order), 1024):
                    logits, target = forward(order[start : start + 1024])
                    loss = -(target * torch.log_softmax(logits, 1)).sum(1).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                model.eval()
                sse, correct = 0.0, 0
                with torch.no_grad():
                    for start in range(0, len(vi), 2048):
                        logits, target = forward(vi[start : start + 2048])
                        pred = logits.softmax(1)
                        sse += float(((pred - target) ** 2).sum().item())
                        correct += int((pred.argmax(1) == target.argmax(1)).sum().item())
                mse = sse / (len(vi) * 12)
                row = dict(
                    job=job,
                    lr=lr,
                    weight_decay=wd,
                    epoch=epoch,
                    validation_mse=mse,
                    validation_accuracy=correct / len(vi),
                )
                logs.append(row)
                if mse < best:
                    best = mse
                    torch.save(
                        dict(
                            state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                            feature_mean=mean,
                            feature_std=sd,
                            selection=row,
                            lags=lags.cpu().numpy(),
                            active_slots=active,
                            window_frames=window,
                            feature_type=kind,
                            selection_rule="all_mse",
                            target="robust_seed2",
                            seed=protocol["seed"],
                            participants=participants,
                        ),
                        result / "model.pt",
                    )
                if mse < local - 1e-5:
                    local, bad = mse, 0
                else:
                    bad += 1
                if epoch % 5 == 0 or bad >= 4:
                    print(json.dumps(row), flush=True)
                if bad >= 4:
                    break
        write_csv(result / "training_history.csv", logs)
        ck = torch.load(result / "model.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        labels = np.empty(len(ei), dtype=np.uint8)
        with torch.no_grad():
            for start in range(0, len(ei), 2048):
                logits, target = forward(ei[start : start + 2048])
                labels[start : start + len(logits)] = logits.argmax(1).cpu().numpy()
        labels = labels.reshape(2 * participants, 1000)
        np.save(result / "test_labels.npy", labels)
        accuracy_rows, part_arrays = [], {}
        for name, mask in [("all", np.ones_like(six)), ("six_fit", six)]:
            hit = ((labels == truth) & mask).sum(1).reshape(participants, 2).sum(1)
            n = mask.sum(1).reshape(participants, 2).sum(1)
            acc = np.divide(hit, n, out=np.full(participants, np.nan), where=n > 0)
            cm = np.bincount((12 * truth[mask] + labels[mask]).astype(int), minlength=144).reshape(
                12, 12
            )
            part_arrays[name + "_accuracy"] = acc
            part_arrays[name + "_support"] = n
            part_arrays[name + "_confusion"] = cm
            accuracy_rows.append(
                dict(
                    job=job,
                    window_frames=window,
                    subset=name,
                    frames=int(n.sum()),
                    correct=int(hit.sum()),
                    pooled=float(hit.sum() / n.sum()) if n.sum() else float("nan"),
                    participant_mean=float(np.nanmean(acc)) if (n > 0).any() else float("nan"),
                    participant_sd=float(np.nanstd(acc, ddof=1))
                    if (n > 0).sum() > 1
                    else float("nan"),
                    participants=int((n > 0).sum()),
                )
            )
        np.savez_compressed(result / "participant_results.npz", **part_arrays)
        write_csv(result / "accuracy.csv", accuracy_rows)
        status = dict(
            status="complete",
            job=job,
            selection=ck["selection"],
            elapsed_seconds=time.time() - started,
            target="robust_seed2",
            reference_checkpoint=str((predictions_dir / "complex_30_all_mse.pt").resolve()),
            posterior_path=str((p / "data/hmm_alpha_robust_seed2.npy").resolve()),
            all_mean=accuracy_rows[0]["participant_mean"],
        )
        (result / "complete.json").write_text(json.dumps(status, indent=2))
        print(json.dumps(status), flush=True)
        del x, model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--derivatives",
        type=Path,
        default=Path(os.environ.get("HCP_DERIVATIVES", "/configure/HCP_DERIVATIVES")),
    )
    parser.add_argument("--predictions-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--jobs", required=True)
    main(parser.parse_args())
