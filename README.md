# CPC–HMM: travelling waves and resting-state network states

Code for analysing CPC travelling-wave coordinates, ICA networks and HMM states, and generating main Figures 1–4 and Supplementary Figures 1–4.

**Download data → preprocess → analyse → plot.** Accuracy, retained variance, consensus coverage and transition counts are computed from the supplied data and fitted models. They are not required to match previously reported values.

If the HCP data and templates are already stored locally, start at **2. Preprocess**.
If the aligned cortical/ICA arrays and geometric eigenmodes have already been
generated, configure their paths and continue at **3. Analyse**.

## 1. Manually download data

All datasets, atlases and surface templates must be downloaded manually from their providers. Review and accept the applicable access and data-use terms before downloading. The analysis and plotting programs read local files only; they do not download missing data or accept agreements on your behalf. Missing inputs must be obtained and placed locally before rerunning a program.

The MIT license covers this repository's code, not third-party datasets or templates. Those resources retain their providers' terms and are not bundled here. Package installation commands install software dependencies; they do not obtain the study datasets.

Manually obtain the following inputs:

| Input | Required files |
| --- | --- |
| HCP resting-state ICA-FIX data | `rfMRI_{run}_Atlas_hp2000_clean.dtseries.nii`, for REST1_LR, REST1_RL, REST2_LR and REST2_RL |
| HCP-provided group ICA50 time courses | `NodeTimeseries_3T_HCP1200_MSMAll_ICAd50_ts2`; one 4,800 × 50 text file per participant |
| HCP-provided ICA50 spatial maps | `groupICA_3T_HCP1200_MSMAll_d50.ica/melodic_IC.dscalar.nii` |
| Cortical templates | S900 surfaces, registration spheres and vertex-area metrics listed in [PREPROCESSING.md](docs/PREPROCESSING.md) |
| FreeSurfer surfaces | `fsaverage4/surf/{lh,rh}.{inflated,pial,sphere}` |
| Geometry surfaces | Nilearn fsaverage4 white, pial and sphere surfaces (manual download instructions below) |

### Data and template sources

- **HCP ICA-FIX scans and official ICA50 time courses/maps:** follow the [HCP S1200 release instructions](https://www.humanconnectome.org/study/hcp-young-adult/document/1200-subjects-data-release), including the linked data-use terms and access procedure. Select the exact packages and filenames listed above.
- **S900 surfaces, source registration spheres and vertex-area metrics:** manually obtain the files listed in [PREPROCESSING.md](docs/PREPROCESSING.md) from the linked template providers.
- **HCP fsaverage4 target spheres and area metrics:** manually obtain them from [HCPpipelines resample_fsaverage](https://github.com/Washington-University/HCPpipelines/tree/master/global/templates/standard_mesh_atlases/resample_fsaverage), following the provider's terms. Place them in the local preprocessing template directory.
- **FreeSurfer plotting surfaces:** supply the local `fsaverage4` subject from your separately obtained FreeSurfer distribution and set `SUBJECTS_DIR` accordingly.
- **Geometry white/pial/sphere surfaces:** follow the manual archive instructions in step 2 below.

Here “downloaded data” means **HCP-preprocessed ICA-FIX data**. This repository does not rerun HCP preprocessing or estimate the official ICA50 decomposition.

Use the existing local HCP downloads; downloading them again is unnecessary. Prepare `subjects.txt`, one participant ID per line, from all 1,003 participants with the four required 1,200-frame acquisitions and corresponding ICA50 data. This file specifies the common processing order for cortical and ICA arrays; it is not a separately selected study cohort. Use the same order throughout. Conversion supports smaller subsets, but full-cohort fitting and figure analyses retain the study dimensions.

## 2. Preprocess

### Install

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
```

Install Connectome Workbench separately and make `wb_command` available. Fitting uses PyTorch; select an available device below. Full-cohort arrays and decoder training require substantial RAM and, when using CUDA, GPU memory. For plotting already generated inputs, `requirements-figures.txt` is sufficient.

### Download geometry surfaces

Download the geometry templates manually before preprocessing. The programs only read local files.

Manually download and extract the [fsaverage4 surface archive used by Nilearn 0.12.1](https://osf.io/28uma/download). Place these six files in `/path/to/templates/fsaverage4`:

- `white_left.gii.gz`, `white_right.gii.gz`
- `pial_left.gii.gz`, `pial_right.gii.gz`
- `sphere_left.gii.gz`, `sphere_right.gii.gz`

Templates must preserve the vertex/face ordering of the functional resampling sphere. The generator checks this ordering and stops on a mismatch. Do not substitute a reindexed template without also updating the functional resampling inputs.

The HCP resampling sphere files are included among the preprocessing templates listed in [PREPROCESSING.md](docs/PREPROCESSING.md).

### Convert cortical and ICA inputs

Replace paths in these commands with your download locations:

```bash
python workflows/prepare_inputs/prepare_hcp.py \
  --subjects /path/to/subjects.txt \
  --ica-pattern '/path/to/ICA50/{subject}.txt' \
  --cortical-kind cifti \
  --cortical-pattern '/path/to/HCP/{subject}/MNINonLinear/Results/rfMRI_{run}/rfMRI_{run}_Atlas_hp2000_clean.dtseries.nii' \
  --templates /path/to/templates \
  --output /path/to/new-inputs

python workflows/prepare_inputs/generate_geometry.py \
  --surface-dir /path/to/templates/fsaverage4 \
  --templates /path/to/templates \
  --mask-dir /path/to/new-inputs/geometry_masks \
  --output /path/to/analysis-derivatives/wmy/geometry/Eigenmodes_fs4
```

The conversion also saves nonzero-support masks from participant `100206`'s REST1_LR and REST1_RL **before standardization**. This participant must be included in `subjects.txt`; for another cohort, explicitly select an included participant with `--geometry-reference ID`. Changing this reference can change the mask and geometric basis.

`generate_geometry.py` averages fsaverage4 white/pial coordinates, removes masked vertices and their incident triangles, and computes 200 modes per hemisphere with LaPy, including the constant mode. It requires identical LR/RL masks and a connected mesh. Both preparation and generation require new output directories. These modes are computed directly on fsaverage4, following the finite-element approach of [Pang et al. (2023)](https://doi.org/10.1038/s41586-023-06098-1); the study uses a different mesh and functional-support mask from that paper's fsLR32k implementation.

Actual cortical preprocessing is: surface smoothing with sigma 2.12 mm (volume sigma 0); fifth-order Butterworth 0.01–0.10 Hz filtering, TR 0.72 s, SOS forward/backward with 33-frame odd padding; `ADAP_BARY_AREA` resampling to fsaverage4; then within-run standardization. No pre-filter standardization, additional detrending or added global signal regression is performed. The literature's different standardization order is noted in the filter function. ICA50 time courses are standardized separately within each run, without additional filtering or ICA fitting.

Outputs are ordered participant × `[REST1_LR, REST1_RL, REST2_LR, REST2_RL]`. A completed conversion writes `conversion_settings.txt` with `complete=true`. See [PREPROCESSING.md](docs/PREPROCESSING.md) for required templates and the alternative entry point for existing filtered fsaverage4 metrics.

### Configure paths

Use a new derivative directory and set these variables in the shell used for subsequent commands:

```bash
export HCP_DERIVATIVES=/path/to/analysis-derivatives
export HCP_CORTICAL_ROOT=/path/to/new-inputs/cortical
export HCP_ICA_ROOT=/path/to/new-inputs/ica
export HCP_ICA_SPATIAL_FILE=/path/to/melodic_IC.dscalar.nii
export SUBJECTS_DIR=/path/to/freesurfer/subjects
export HCP_SOURCE_PACKAGE=/path/to/new-figure-sources
export HCP_DEVICE=cuda:0
```

`HCP_DERIVATIVES` contains generated analyses and geometric eigenmodes. `HCP_SOURCE_PACKAGE` will be assembled from analysis outputs in step 4; it is not another HCP download. Alternatively, configure the data roots in `paths.local.json` using [paths.example.json](paths.example.json), and launch an individual program through `run.py --paths paths.local.json --script …`.

## 3. Analyse

REST1_LR fits the CPCA basis and HMMs. REST1_RL selects decoder checkpoints. REST2_LR/RL provides evaluation data from the same participants. HMM labels are matched using training data. This tests transfer between acquisitions, not generalization to unseen participants.

### Fit representations and HMMs

Run from the repository root, in order:

```bash
python workflows/analysis_pipeline/fit_representations.py
python workflows/analysis_pipeline/fit_extended_components.py
python workflows/analysis_pipeline/prepare_spatial.py
python workflows/analysis_pipeline/geometry_analysis.py

for tag in robust robust_seed2 consensus_seed5; do
  python workflows/analysis_pipeline/fit_hmm_robust.py --tag "$tag" --iterations 500
done
for tag in robust consensus_seed3 consensus_seed4 consensus_seed6; do
  python workflows/analysis_pipeline/fit_hmm_reliability.py --tag "$tag" --iterations 500
done

python workflows/analysis_pipeline/train_lower_component_decoders.py \
  --counts 3,5,10,20,30,40,50 --device "$HCP_DEVICE"
python workflows/analysis_pipeline/cpca_reliability.py
python workflows/analysis_pipeline/evaluate_reliability.py
```

Each new HMM fit samples a random seed and records it for resuming that fit. `--seed` is optional. Tags such as `robust_seed2` are file identifiers, not prescribed seed values. There are seven fits above: six for the consensus analysis and an additional reference used to describe two-fit agreement. Never create additional fits by copying one model. The iteration limit is a cap; inspect the generated training histories for convergence.

CPC decoders use the real and imaginary coefficients at one analytic time point (60 active real features for CPC30). Geometric decoders use only the real spatial projection of that frame’s preprocessed BOLD signal, with 30, 100, 200, 300 or 400 real coefficients across both hemispheres. No Hilbert transform is applied to geometric inputs. The main single-frame comparisons concatenate no neighbouring frames and estimate the HMM posterior for the same time point. Offline filtering, CPC Hilbert transformation and HMM smoothing use the recorded scan, so this is retrospective state reconstruction. Checkpoints are selected by all-frame REST1_RL posterior MSE; agreement frames are used only for evaluation.

The first 30 complex coordinates are used for state analyses; extended projections also support component-count comparisons. Six-fit consensus coverage and decoding accuracy are measured after fitting. Missing support is an undefined estimate, not a requirement to recreate a historical result.

### Generate figure-specific results

Follow the commands in [ANALYSIS.md](docs/ANALYSIS.md):

| Figure | Analysis |
| --- | --- |
| 1 | Single-CPC fields, training mode contributions and held-out variance summaries |
| 2 | State-associated amplitude/phase, single-frame decoding versus CPC count, all-frame confusion, window-length controls, amplitude/phase ablations |
| 3 | HMM transitions, individual CPC trajectories, single-frame accuracy near transitions, amplitude/phase changes and phase-conditioned transition probabilities |
| 4 | Individual and cumulative geometric contributions to CPCs, real BOLD reconstruction, decoding with 30/100/200/300/400 bilateral real geometric coefficients |
| Supplementary 1 | Spatial amplitude and phase for CPC1–30 |
| Supplementary 2–3 | ICA50/HMM12 descriptions, instantaneous CPC–ICA correspondence and observed BOLD maps grouped by HMM versus CPC-decoded labels |
| Supplementary 4 | Temporal-context controls, HMM fit reproducibility, six-fit confusion and consecutive-frame CPC differences |

Not every possible transition must occur. Unobserved transitions or unsupported estimates remain missing rather than being assigned a result. Structural and numerical checks validate dimensions, ordering, probability normalization and internal consistency; no historical accuracy or event count is an acceptance criterion.

Main Figure 2f shows CPC30 subspace overlap across acquisition pairs. The temporal-context comparison is in Supplementary Figure 4a.

The additional temporal-context experiment fits windows of 3, 5, 10, 20 and 50 frames ending at the target frame. Each has a repeated-current-frame control with the same architecture; both one-frame references reuse the main CPC30 checkpoint. Amplitude-only and phase-only decoders are trained separately. These controls reconstruct the current state, not a future transition. See [the control protocol](workflows/decoding_controls/README.md) and [analysis commands](docs/ANALYSIS.md#figure-2).

### Optional HMM algorithm comparisons

The comparison uses the first 100 participants. Run EM and Variational Bayes with six randomly sampled seeds:

```bash
python workflows/hmm_algorithm_validation_20260921/run_pilot.py
python workflows/hmm_algorithm_validation_20260921/compare_pilot.py
python workflows/hmm_algorithm_validation_20260921/plot_comparison.py
```

For official GLHMM, install `requirements-glhmm.txt`, run six fits using the seed list saved at `workflows/hmm_algorithm_validation_20260921/pilot/seeds.json`, then compare and plot. See the [GLHMM instructions](workflows/glhmm_comparison_20260921/README.md). Matching uses training outputs; held-out agreement measures consistency between methods, not accuracy against known biological states.

## 4. Plot

Assemble the spatial figure sources after completing the shared analyses:

```bash
python workflows/prepare_inputs/prepare_figure_sources.py \
  --derivatives "$HCP_DERIVATIVES" --output "$HCP_SOURCE_PACKAGE"
```

Generate and place each figure's analysis outputs using [ANALYSIS.md](docs/ANALYSIS.md). The required files and their locations are listed in [FIGURE_INPUTS.md](docs/FIGURE_INPUTS.md). Then render:

```bash
python workflows/cpca_figure1/code/make_figure.py --root workflows/cpca_figure1
python workflows/main_results_figures_v4/code/plot_figures.py
python workflows/figure3_wave_transitions/code/plot_figure3.py
python workflows/figure4_geometry/code/make_figure.py
python workflows/supplementary_atlases_20260921/code/make_figures.py
python workflows/supplementary_figures_2_3_20260921/code/make_supplements.py
python workflows/supplementary_controls/code/plot_controls.py
```

Figures are written beside their workflows. PDF text remains editable. Overall figure titles and footer notes are omitted; panel headings, axes and legends remain. Reuse of an old output directory can mix different fits; use a fresh checkout/output tree for a new analysis. Some fitting scripts execute on import and overwrite score arrays, so run them as programs rather than importing them.

## Verification and license

The current release uses single-frame CPC and real geometric decoders, with separate temporal-context and amplitude/phase controls. Checks cover array alignment, current-frame indexing, missing-state support, participant aggregation, geometric reconstruction identities and figure rendering. The figure inputs are generated from fitted outputs; no accuracy, agreement coverage or state-map similarity is a required result.

The new control fits were run on the full study cohort before packaging. Publishing this update does not rerun HCP preprocessing or refit all HMMs. Earlier pipeline checks included the seven HMM fits required above and six fits per method in the optional EM/Variational Bayes/GLHMM comparison. Random initializations and numerical-library versions can change fitted states; completion and convergence are separate entries in fit metadata.

Renderers are checked in a fresh workflow copy using saved study inputs. PDF/SVG text is retained as text. No datasets, trained models, participant traces, checksum manifests or separate plotting reports are distributed.

Project-owned code is MIT. The HMM-MAR-derived comparison component retains GPL-3.0. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Data and trained models are not distributed, and code licenses do not grant data access or redistribution rights.
