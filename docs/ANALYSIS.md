# Generate the figure inputs

This repository includes the retained analysis programs as well as the renderers. The study source is ICA-FIX-denoised resting-state fMRI data downloaded from HCP. The programs below use prepared cortical BOLD arrays and the HCP-provided ICA50 time courses, together with cortical surfaces and geometric eigenmodes. ICA50 refers to the HCP1200 MSMAll 50-component group-ICA release; the study does not refit these components. They do not rerun HCP preprocessing or ICA-FIX denoising. Conversion and organization of downloaded inputs are provided in `workflows/prepare_inputs/`; start with [PREPROCESSING.md](PREPROCESSING.md). Geometric eigenmodes are generated from manually supplied local surface templates and functional-support masks by `generate_geometry.py`; optional format conversion is also included. The HMM input `X_ICA50_zscore.npy` contains the supplied within-scan standardized ICA50 time courses; the included converter reproduces the recovered per-run standardization. Neither the time series nor trained models are distributed here.

Install `requirements-analysis.txt`. Set `HCP_DERIVATIVES`, `HCP_CORTICAL_ROOT`, `HCP_ICA_ROOT`, and, for spatial extraction, `HCP_ICA_SPATIAL_FILE`. Set `SUBJECTS_DIR` to your FreeSurfer subjects directory; its default is `/opt/freesurfer/subjects`. The spatial extractor reads `fsaverage4/surf/` there. `HCP_DEVICE` selects the device for CPCA fitting (default `cuda:1`) and reliability (default `cuda:0`); decoder scripts expose `--device`.

## Shared inputs and ordering

The retained study code expects 1,003 participants × four acquisitions × 1,200 frames. Acquisition order within each participant is REST1_LR, REST1_RL, REST2_LR, REST2_RL. Cortical BOLD is `HCP_CORTICAL_ROOT/input_hmm_order/group_fs4_concat_z_hmm_order.npy`, shape `(4814400, 5124)` before vertex exclusion. ICA input is `HCP_ICA_ROOT/X_ICA50_zscore.npy`, reshaped `(4012, 1200, 50)` in the identical order. Geometric inputs are under `HCP_DERIVATIVES/wmy/geometry/Eigenmodes_fs4`.

Below, `BASE` means `HCP_DERIVATIVES/wave_rsn_revision_20260906`; `REV` means `BASE/revision_20260910`. Use a fresh derivative tree with `data/` and `results/` folders under both `BASE` and `REV`. Some original programs execute on import and open writable arrays: execute them as scripts, not as importable libraries. Full-cohort fitting is computationally expensive and is not launched by installation.

REST1_LR fits the basis and decoder; REST1_RL selects decoder checkpoints; REST2_LR/RL evaluates them in the same participants. This is acquisition transfer. The six-HMM agreement mask is an evaluation subset, not a new training target.

## Upstream representations, HMM and decoders

Programs are in `workflows/analysis_pipeline/`. These programs implement the study’s CPCA, Gaussian EM HMM, decoding and reliability analyses:

| Order | Program | Generated inputs |
|---|---|---|
| 1 | `fit_representations.py` | REST1_LR CPCA/PCA basis and projections under `BASE/data` |
| 2 | `fit_extended_components.py` | Extended training covariance, basis and `cpca_scores_200.npy`; the first 30 coefficients are used by current state analyses |
| 3 | `prepare_spatial.py` | `surfaces_and_eigenmodes.npz` from supplied geometry and FreeSurfer surfaces |
| 4 | `geometry_analysis.py` | Per-CPC geometric energy increments and spatial component properties |
| 5 | `fit_hmm_robust.py --seed … --tag … --iterations …` | Original reference HMM posteriors and parameters under `BASE` |
| 6 | `fit_hmm_reliability.py --seed … --tag … --iterations …` | Additional HMM fits under `REV` |
| 7 | `train_lower_component_decoders.py --counts 3,5,10,20,30,40,50 --device cuda:0` | CPC-count checkpoints and held-out predictions; bundled `rank_protocol.json` supplies the recorded training settings |
| 8 | `cpca_reliability.py` | Acquisition-specific CPC bases, overlap, subspace and variance statistics under `REV` |
| 9 | `evaluate_reliability.py` | Training-derived HMM matching, six-fit masks, decoding and reliability statistics under `REV` |

The matching evaluator reads `robust_seed2` and `consensus_seed5` from `BASE`, and `robust`, `consensus_seed3`, `consensus_seed4`, `consensus_seed6` from `REV`. The additional `robust` posterior under `BASE` is used for descriptive two-fit agreement metrics; it does not select the decoder checkpoint. Preserve these distinct fit versions when replaying the study. Do not replace all tags with copies of one fit. Each new fit samples and saves a random initialization seed; `--seed` is optional. Use the commands in README to produce all seven required fit files. The tag names identify outputs and do not specify numeric seeds.

The single-frame decoder computes descriptive two-fit agreement directly from the posteriors using its training-derived matching. All CPC and geometry checkpoints are selected by all-frame validation posterior MSE. CPC outputs are written to `BASE/data/single_frame_decoders/{predictions,results}` by default, or to `--output`. CPC decoders receive the real and imaginary parts of one analytic time point, with no neighbouring frames; geometric decoders instead receive one frame’s real BOLD projection without Hilbert features. Filtering, Hilbert transformation and HMM smoothing remain offline operations; these estimates reconstruct current state identity and are not forecasts. Extended CPCA reads the target label from the bundled `rank_protocol.json` for descriptive metadata only; CPCA fitting does not depend on an HMM target.

Cohort dimensions and input consistency are checked. Accuracy, common-frame coverage, component selection and transition counts are computed from the current fits, with no required historical values.

## Figure 1 and Supplementary Figure 1

`cpca_figure1/code/prepare_sources.py --source SOURCE_PACKAGE --root workflows/cpca_figure1` prepares the group summary inputs. `component_variance.py --root workflows/cpca_figure1` generates participant-level component and cumulative variance summaries used for the SD error bars. Then run `make_figure.py`.

Run `workflows/prepare_inputs/prepare_figure_sources.py --derivatives HCP_DERIVATIVES --output SOURCE_PACKAGE` to assemble the source directory. Its layout consists of `figure_data/cpca_basis_REST1_LR.npz` (from `REV/data`), `figure_data/surfaces_and_eigenmodes.npz` (from `BASE/data`), and `source_data/` containing the `cpca_*` reliability CSVs from `REV/results`. The assembler also copies the component-property and geometric-summary files. Figure 1 reads its basis directly from `REV/data/cpca_basis_REST1_LR.npz`.

Supplementary Figure 1 reads the same basis and surfaces. Set `HCP_SOURCE_PACKAGE` to this source package; its renderer creates `source_data/` and copies the two NPZ inputs. Alternatively, unset this variable and place both files in the figure's `source_data/` directory. An explicitly configured bundle takes precedence over previous local copies.

## Figure 2

After generating the single-frame checkpoints and six-fit masks, run the additional controls. All windows end at the frame whose current state is reconstructed. No future-state target is used.

```bash
python workflows/decoding_controls/code/fit_decoding_controls.py \
  --derivatives "$HCP_DERIVATIVES" --out /path/to/decoding-controls \
  --device "$HCP_DEVICE" \
  --jobs history_3,history_5,history_10,history_20,history_50,repeat_3,repeat_5,repeat_10,repeat_20,repeat_50,amplitude_1,phase_1

python workflows/main_results_figures_v4/code/aggregate.py --output /path/to/fig2-analysis
python workflows/main_results_figures_v4/code/add_comparisons.py --output /path/to/fig2-analysis
python workflows/decoding_controls/code/summarize.py \
  --derivatives "$HCP_DERIVATIVES" --fits /path/to/decoding-controls \
  --output /path/to/fig2-analysis/results
python workflows/main_results_figures_v4/code/prepare_inputs.py \
  --analysis /path/to/fig2-analysis --revision /path/to/REV --derivatives /path/to/BASE \
  --output workflows/main_results_figures_v4/source_data
python workflows/main_results_figures_v4/code/plot_figures.py
```

The same `--predictions-dir` may be supplied to each program (default `BASE/data/single_frame_decoders/predictions`). It contains the CPC30 checkpoint and all seven CPC-count prediction arrays. Use the same directory throughout. Jobs can be split across devices using disjoint `--jobs` lists; existing fit directories, including partial attempts, are preserved. The [control protocol](../workflows/decoding_controls/README.md) specifies the shared training budget and the difference between history and repeated-frame inputs.

`aggregate.py` generates amplitude/phase profiles, all-frame `confusion.csv` and separate `consensus_confusion.csv`. `add_comparisons.py` generates component-count accuracies. `summarize.py` recomputes control accuracies from their saved test labels. `prepare_inputs.py` collects these tables and generates the fixed example from scan 2, frames 300–499; it does not select a new example based on accuracy. Main panel e uses all frames; panel f shows CPC30 subspace overlap across acquisition pairs, with their mean and SD. The temporal-context curve and six-fit confusion matrix are shown in Supplementary Figure 4a,c.

Component-count accuracy averages available run accuracies within each participant. Window/feature tables pool eligible frames within each participant before averaging participants; the displayed all-frame estimates are identical under these two aggregations because each run contributes 1,000 frames. Error bars show between-participant SD. The six-fit subset is selected using HMM agreement and is not representative of all evaluation frames.

## Figure 3

Generate all six panels from the same score array and posterior file:

```bash
python workflows/figure3_wave_transitions/code/prepare_inputs.py \
  --scores "$HCP_DERIVATIVES/wave_rsn_revision_20260906/data/cpca_scores_200.npy" \
  --posterior "$HCP_DERIVATIVES/wave_rsn_revision_20260906/data/hmm_alpha_robust_seed2.npy" \
  --predictions "$HCP_DERIVATIVES/wave_rsn_revision_20260906/data/single_frame_decoders/predictions/complex_30_all_mse_eval_predictions.npy" \
  --output workflows/figure3_wave_transitions/source_data
python workflows/figure3_wave_transitions/code/plot_figure3.py
```

The new source-data directory receives the HMM transition matrix, individual CPC examples, accuracy relative to the nearest HMM transition, and all 132 amplitude/phase/probability cells. Timing uses the entire 1,200-frame HMM sequence to locate transitions, then evaluates frames 100:1100. Zero is the first frame assigned to the new state; equal-distance ties use the earlier transition. Each eligible frame is counted once. Counts are pooled within participants, followed by participant means and SDs. No six-fit agreement or correct-classification filter selects these frames.

The same pass also saves participant-weighted histograms and quartiles of Euclidean differences between consecutive 30-CPC complex vectors for Supplementary Figure 4. These raw-scale differences span one TR (0.72 s); they are not ratios or matched-event contrasts. The amplitude/phase pre/post tests remain participant-level with joint BY correction. Unsupported estimates remain missing.

The three fixed illustration anchors are supplied in `example_anchors.csv`; changed fits use the nearest actual transition in the same run. Replace that file via `--examples` for a different participant order. These examples illustrate individual trajectories and are not a representative event sample. Full definitions and the input/output commands are in the [Figure 3 README](../workflows/figure3_wave_transitions/README.md).

## Figure 4

Programs are in `workflows/figure4_geometry/code/`:

1. `geometry_activity.py --source /path/to/BASE/data --raw /path/to/cortical/input_hmm_order/group_fs4_concat_z_hmm_order.npy --output /path/to/activity --device cuda:0` projects real CPC phase snapshots and streams the real training BOLD to calculate reconstruction errors. CPC reconstructions retain the existing real and imaginary CPC coefficients. The geometric projection does not construct an analytic signal. `--stats /path/to/activity/real_activity_sufficient_stats.npz --output /path/to/recalculated` regenerates the activity tables without rereading BOLD.
2. `direct_decoding.py --stage project --output /path/to/HCP_DERIVATIVES/wave_geometry_decoder_20260918_01/results --device cuda:0` generates a float32 array of real geometric coefficients as `X_real @ Q`, with separate hemispheric QR bases.
3. Run `direct_decoding.py --stage fit --window-frames 1 --conditions geo15,geo50,geo100,geo150,geo200 --output /path/to/geometry --device cuda:0`. The same output directory must contain the native coefficient array and projection validation produced by step 2 (or read-only links to them). These counts are per hemisphere. All five conditions use one frame and the same training/validation settings.
4. Run `direct_decoding.py --stage summarize --conditions geo15,geo50,geo100,geo150,geo200 --output /path/to/geometry` for all-frame summaries.
5. Run `evaluate_consensus.py --decoder-root /path/to/geometry --cpc30-predictions /path/to/BASE/data/single_frame_decoders/predictions/complex_30_all_mse_eval_predictions.npy --cpc30-checkpoint /path/to/BASE/data/single_frame_decoders/predictions/complex_30_all_mse.pt --output /path/to/fig4-evaluation`. This evaluates all five counts and the CPC30 reference on the same six-fit common frames and writes `export/`. The evaluator rejects checkpoints without the matching single-frame metadata.
6. Copy the activity outputs and evaluation `export/` files to `workflows/figure4_geometry/source_data/`. These include `geometry_incremental_energy_real.npz`, `cpca_real_activity.csv` and `geometry_real_activity.csv`. With `HCP_SOURCE_PACKAGE` set, `make_figure.py` copies the CPC basis and surfaces from that bundle; otherwise supply `cpca_basis_REST1_LR.npz` and `surfaces_and_eigenmodes.npz` locally. To extend the real BOLD curve to 400 CPCs, run `real_cpc_curve.py --data /path/to/BASE/data --out workflows/figure4_geometry/source_data --components 400`; this uses saved real and analytic training covariances and checks the first 200 components against the directly calculated residuals. Then run `make_figure.py`.

`evaluate_training.py` retains the training-set evaluation of saved decoders. The five plotted bilateral geometric mode counts are 30, 100, 200, 300 and 400. The BOLD reconstruction panel uses CPC count or bilateral geometric mode count: K CPCs are plotted at K, and M geometric modes per hemisphere are plotted at 2M. Each CPC retains real and imaginary coefficients; each geometric mode has one real coefficient. Both representations reconstruct the same real BOLD target. The state comparison evaluates different input representations: CPCs include analytic quadrature information, whereas geometry uses only instantaneous real projections. Participant accuracy averages the available run-specific consensus accuracies; a run without consensus frames is undefined. Participants with no supported run are excluded from this summary, with the supported count saved in the output. `GRID_EXTENSION_PROTOCOL.md` records the current single-frame decoder settings and the common-state evaluation definition.

## Supplementary Figures 2–3

`cpc_correspondence_20260921/code/analyze_ica.py` generates the instantaneous CPC–ICA linear maps, functional-connectivity arrays and fixed examples under `HCP_DERIVATIVES/cpc_correspondence_20260921_01`. Copy `figure_arrays.npz`, `fixed_example.npz`, `linear_model.npz`, `participant_results.npz` and `complete.json` to `workflows/supplementary_figures_2_3_20260921/source_data/`. The renderer checks the fixed example against its corresponding single-time-point inputs and fitted linear mapping.

Generate observed cortical maps using both HMM labels and single-frame decoder labels:

```bash
python workflows/cpc_correspondence_20260921/code/state_maps.py \
  --scores /path/to/BASE/data/cpca_scores_200.npy \
  --posterior /path/to/BASE/data/hmm_alpha_robust_seed2.npy \
  --predictions /path/to/BASE/data/single_frame_decoders/predictions/complex_30_all_mse_eval_predictions.npy \
  --basis /path/to/REV/data/cpca_basis_REST1_LR.npz \
  --bold "$HCP_CORTICAL_ROOT/input_hmm_order/group_fs4_concat_z_hmm_order.npy" \
  --out /path/to/state-maps
```

Copy its `decoded_state_maps.npz`, `decoded_state_spatial_metrics.npz`, `decoded_state_map_by_run.csv` and `decoded_state_map_summary.csv` to the supplement's `source_data/`. Both labelings group the same observed BOLD, including misclassified frames. A paired run/state comparison requires both labelings to contain that state. Maps average frames within run, supported runs within participant, then participants. Spatial Pearson correlation and zero-activity-baseline R² are computed within runs before averaging within participants; their SDs are between participants. Unsupported states remain missing. `state_reference_all` separately retains all HMM-assigned frames for Supplementary Figure 2; it is not restricted by decoder support.

Also copy Figure 2's `state_profiles.npz`, the cortical geometry NPZ, and the reference HMM parameters as `HMM_reference.npz`. Supply the HCP ICA50 spatial map as `melodic_IC.dscalar.nii` and the left/right `S900.*.midthickness_MSMAll.32k_fs_LR.surf.gii` files. Run `make_supplements.py` to render both supplements.

## Supplementary Figure 4

Temporal context, HMM reproducibility, consensus confusion and consecutive-frame differences are retained as complementary controls:

```bash
python workflows/supplementary_controls/code/prepare_inputs.py \
  --revision /path/to/REV \
  --figure2 workflows/main_results_figures_v4/source_data \
  --figure3 workflows/figure3_wave_transitions/source_data \
  --output workflows/supplementary_controls/source_data
python workflows/supplementary_controls/code/plot_controls.py
```

CPC subspace overlap in main Figure 2f and matched HMM assignment disagreement in Supplementary Figure 4b evaluate different output spaces and are not interchangeable accuracy measures. The difference distributions use participant weighting; boxes show quartiles, lines medians, diamonds means, and whiskers the most extreme observed values within 1.5×IQR.

## Verification scope

The code checks input shapes, run ordering, probability normalization, single-frame checkpoint metadata and consistency between cortical observations and CPC scores. Numerical checks do not require any historical accuracy, confusion entries or map correlations. Full-cohort control fitting used the existing fixed basis and HMM outputs; publication checks do not rerun all upstream fitting or ICA-FIX preprocessing.

HMM random seeds and numerical-library versions can change fitted states. The optional EM/Variational Bayes/GLHMM comparison retains six fits per method on the first 100 participants. Iteration-cap outcomes remain recorded separately from convergence. No scientific result is an acceptance threshold in this release.
