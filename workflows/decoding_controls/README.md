# Temporal-context and feature controls

These controls decode the **current** HMM posterior from a fixed CPC basis.
They do not refit CPCA or HMMs. The inputs use offline filtering/Hilbert
transformation and smoothed HMM posteriors; even a history-only decoder here
is not an online forecast.

## Inputs and fitting

- `HCP_DERIVATIVES/wave_rsn_revision_20260906/data/cpca_scores_200.npy`:
  complex coefficients, participant × four acquisitions, 1,200 frames each.
- `data/hmm_alpha_robust_seed2.npy`: aligned reference posteriors, 12 states.
- `data/single_frame_decoders/predictions/complex_30_all_mse.pt`:
  selected single-frame CPC30 checkpoint; override with `--predictions-dir`.
- `revision_20260910/data/updated_consensus_masks.npz`: evaluation masks and
  scan indices. Agreement never selects training frames or checkpoints.

REST1_LR trains the decoder, REST1_RL selects its checkpoint, and REST2_LR/RL
evaluates it in the same participants. Targets are soft HMM posteriors. Training
uses frames 100:1100 with stride 4, validation stride 10, evaluation every frame.

| Input | Definition |
| --- | --- |
| History, W = 3, 5, 10, 20, 50 | Re/Im CPC1–30 at t−W+1,…,t |
| Repeated frame, same W | The coefficients at t repeated W times |
| Amplitude | Absolute CPC1–30 coefficients at t |
| Phase | Cosine/sine of CPC1–30 phase at t; zero amplitude maps to zero |
| Full complex / W = 1 | The existing single-frame CPC30 checkpoint and predictions |

History and repeated-frame controls have the same architecture for each W:
400W nominal input slots, hidden layers 128 and 64, ReLU and dropout 0.1.
Inactive zero columns are removed **after** full-width initialization, preserving
the remaining weights and random-number state. Only 60W columns are active;
amplitude uses 30 and phase 60. Increasing W therefore changes active model
capacity; the repeated-frame control measures this effect without temporal
information. This is not a parameter-count-matched amplitude-versus-phase test.

Complex features reuse the main decoder's training normalization. Amplitude
and phase features use their own REST1_LR means and SDs (frames 51:1100, stride 5).
The shared `analysis_pipeline/rank_protocol.json` supplies the seed, four
learning-rate/weight-decay configurations and maximum 30 epochs. AdamW minimizes
soft-target cross entropy; selection uses the lowest all-frame validation
posterior MSE. Early stopping has patience 4 and improvement threshold 1e−5.

## Running and outputs

See [the complete command sequence](../../docs/ANALYSIS.md#figure-2).
Split disjoint `--jobs` lists across devices if desired. Each new job writes its
selected model, training history, test labels and participant accuracies under
`--out/JOB`. Existing directories, including partial fits, are never overwritten;
select a new output root for a retry.

`summarize.py` reads these test labels and the same CPC30 predictions used by
Figure 2. It writes `window_accuracy.csv`, `feature_accuracy.csv` and paired
participant differences in `window_accuracy_difference.csv`. Accuracies pool
eligible frames within each participant, then average participants; SD is
between participants. All-frame and six-fit subsets are separate rows. The
main window/feature panels display all frames. Missing support stays undefined.
