# Figure 4: six-HMM common-state evaluation

## Target

Use reference `robust_seed2` and `consensus_seed5` from BASE, and `robust`, `consensus_seed3`, `consensus_seed4`, `consensus_seed6` from REV. Match states only with REST1_LR posterior correlations. A test frame is eligible when all six aligned hard labels agree; neither decoder output nor a confidence threshold determines eligibility.

Rebuild the mask from current posterior arrays and require equality with the saved `updated_consensus_masks.npz` fits6 mask and scan order. Evaluate all five geometric conditions and CPC30 on identical REST2_LR/RL frames 100:1100. Frame counts are measured, not prescribed.

## Statistics

For each run, divide correctly decoded common-state frames by supported frames. Average available run accuracies within each participant and report the participant mean and SD. A run without common frames is undefined; unsupported participants are omitted and their counts recorded. Pooled accuracy weights frames rather than participants and is reported separately. Participant bootstrap intervals retain both runs together and exclude model-refitting/family uncertainty.

## Inputs and checks

Pass the single-frame geometry result directory, CPC30 predictions and its checkpoint explicitly. Window metadata must specify one frame, lag zero and all-frame validation-MSE selection. Verify prediction dimensions, normalization, ordering and source stability. Single-frame decoding is retrospective reconstruction of the same time point. Keep prior temporal-window results separate; do not mix them into the current figure.

Geometry checkpoints must record `feature_type=real_geometric`, `imaginary_features=0` and `real_coordinates`. CPC30 is a separate analytic reference with 60 active real features.
