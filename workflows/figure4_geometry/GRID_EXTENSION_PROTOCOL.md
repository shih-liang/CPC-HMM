# Figure 4: single-frame geometric decoding

## Conditions

Use 30, 100, 200, 300 and 400 bilateral real geometric coefficients, corresponding to 15, 50, 100, 150 and 200 eigenmodes per hemisphere. Fit all five single-frame decoders. Real native geometric projections can be reused; complex geometric arrays or temporal-window checkpoints are not accepted by this workflow. CPC30 decoding is displayed in Figure 2, with its reference accuracy retained in Figure 4 source tables.

## Fitting

Train on REST1_LR and select on REST1_RL using the fixed reference HMM posterior. Each input contains one time point's real geometric projection coefficients, with no Hilbert-derived quadrature features. The network has 400 padded real input slots, hidden widths 128/64, ReLU and dropout 0.1. Use AdamW with learning rates 0.001/0.0003 and weight decay 0.0001/0.001, batch 1,024, a maximum of 30 epochs per configuration, and patience four for validation posterior MSE improvement exceeding 1e-5. Select the lowest all-frame validation MSE. Scaling uses only REST1_LR. The program saves the window, selected hyperparameters, initialization seed and validation history.

CPC comparison uses the same training/validation frames, hidden widths, optimizer grid and selection rule, with 400 padded input slots. Effective input parameter counts vary with coordinate count. Geometric inputs are real projections without a Hilbert transform. These are offline same-time reconstructions: existing filtering and HMM posterior estimation use complete scans.

Retain every requested condition regardless of accuracy or monotonicity. Test accuracy does not select configurations or seeds.

## Evaluation

Evaluate on the same six-fit unanimous REST2 frames using training-derived HMM label mappings. Average supported run accuracies within participant, then report participant mean ± SD. Pooled accuracy is stored separately. Unsupported estimates remain undefined. Additional intervals resample participants with both runs together; they do not include family dependence or model-refitting uncertainty.

## Outputs

Use a fresh directory for single-frame checkpoints and predictions. Supply that directory and the matching single-frame CPC30 checkpoint/predictions explicitly to `evaluate_consensus.py`. The evaluator checks window metadata, dimensions, prediction normalization, scan ordering and the agreement mask generated from current fits. Preserve previous outputs separately.

Geometry checkpoints must record `feature_type=real_geometric`, `imaginary_features=0` and `real_coordinates`. CPC30 is a separate analytic reference with 60 active real features.
