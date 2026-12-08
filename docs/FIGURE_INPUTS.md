# Required figure inputs

Generate inputs using the programs and placement instructions in [ANALYSIS.md](ANALYSIS.md), then run the renderers. Subject order, masks and state matching must remain consistent throughout.

## Main Fig. 1

Directory: `workflows/cpca_figure1/`. Individual CPC1–6; needs source_data plus the basis, scores, geometry and original example run under the configured data roots.

Panel d uses `cpca_cumulative_variance_distribution.csv` and `cpca_component_variance_distribution.csv` for the REST2 participant means and SDs. The training variance is used for the component annotations above, not as a second series in panel d.

## Main Fig. 2

Directory: `workflows/main_results_figures_v4/`. Needs state profiles, single-frame accuracy, all-frame `confusion.csv`, `cpca_acquisition_subspaces.csv`, `feature_accuracy.csv` and the fixed example. Panel f shows the CPC30 subspace overlap across acquisition pairs; the temporal-context curve is in Supplementary Figure 4a. Example outputs, accuracy-versus-count and confusion must come from the same single-frame decoder series selected by all-frame validation MSE. The renderer rejects missing or incompatible window metadata. `consensus_confusion.csv` is a separate output retained for Supplementary Figure 4.

## Main Fig. 3

Directory: `workflows/figure3_wave_transitions/`. Run its `prepare_inputs.py` on the CPC scores, HMM posteriors and single-frame decoder predictions to generate all inputs in one new `source_data/` directory:

- `transition_summary.npz`: HMM transition matrix, selected CPCs, pre/post means and significance.
- `phase_conditioned_probability.npz`: observed probability within phase bins.
- `examples.npz` and `individual_event_selection.csv`: three individual trajectories and actual event identities.
- `transition_distance_accuracy.csv` and `.npz`: current-state accuracy by signed distance to the nearest HMM transition; participant means and SDs.
- `displacement_plot_inputs.npz` and `violin_statistics.csv`: participant-weighted densities, means, quartiles and whiskers, now displayed in Supplementary Figure 4.
- `transition_coverage.csv`: training/evaluation counts and any selection fallback.

The renderer reads only these locally generated files. No old transition-profile or cumulative-distribution directory is needed.

## Main Fig. 4

Directory: `workflows/figure4_geometry/`. Needs source_data containing spatial geometry, incremental energy, activity statistics and five-count single-frame decoding tables. `consensus_validation.json` must record `window_frames=1`, `window_lags=[0]`, `selection_rule=all_mse`, `feature_type=real_geometric` and `imaginary_features=0`.

Panel b renders the individual geometric contributions, and panel c shows cumulative spatial-energy capture for each CPC. Both use `geometry_incremental_energy_real.npz`, calculated by real QR projection of real CPC phase snapshots. Panel d reads `cpca_real_activity.csv` and `geometry_real_activity.csv` for actual real-BOLD reconstruction R²; its x-axis uses `CPCs` for CPC count and twice `modes_per_hemisphere` for bilateral geometric mode count. Panel e reads `direct_decoding_summary.csv` with participant mean ± SD; `real_coordinates` equals the bilateral geometric mode count because each real geometric mode supplies one coefficient.

## Supplementary Fig. 1

Directory: `workflows/supplementary_atlases_20260921/`. Needs source_data/cpca_basis_REST1_LR.npz and source_data/surfaces_and_eigenmodes.npz.

## Supplementary Figs. 2–3

Directory: `workflows/supplementary_figures_2_3_20260921/`. Needs the complete source_data bundle: ICA/surface files, state maps, HMM parameters, correspondence arrays and fixed examples.

The instantaneous ICA example also needs `linear_model.npz` and `participant_results.npz`. State-map inputs are `decoded_state_maps.npz`, `decoded_state_spatial_metrics.npz`, `decoded_state_map_by_run.csv` and `decoded_state_map_summary.csv`. Both compared maps average observed BOLD with different labels; no CPC-reconstructed BOLD is used in these panels. Supplementary Figure 2 reads `state_reference_all`; Supplementary Figure 3 reads the paired `state_hmm` and `state_decoded` maps.

## Supplementary Fig. 4

Directory: `workflows/supplementary_controls/`. Its preparation script copies `window_accuracy.csv`, `hmm_reliability_pairs.csv`, `consensus_confusion.csv`, `displacement_plot_inputs.npz` and `violin_statistics.csv` from the current shared analyses and Figure 2/3 sources. It performs no new model fitting.

## Data roots

- HCP_DERIVATIVES: existing analysis derivative tree, needed by Figure 1.
- HCP_CORTICAL_ROOT: cortical BOLD arrays prepared from HCP-downloaded ICA-FIX-denoised resting-state fMRI, needed by Figure 1.
- HCP_SOURCE_PACKAGE: prepared directory assembled from analysis outputs, not an HCP-provided package. Figure 4 and Supplement 1 use it when local source copies are absent; Figure 1 preparation accepts it through `--source`. The assembler is `workflows/prepare_inputs/prepare_figure_sources.py`; its inputs come from `analysis_pipeline` as described in ANALYSIS.md.
- HCP_ICA_ROOT: directory containing X_ICA50_zscore.npy for HMM fitting.

The HMM comparison reshapes ICA data as (4012, 1200, 50), with scan order participant × [REST1_LR, REST1_RL, REST2_LR, REST2_RL]. The first 100 participants form the recorded comparison. No HCP arrays or example subject traces are shipped here.
