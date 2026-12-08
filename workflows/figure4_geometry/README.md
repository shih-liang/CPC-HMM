# Main Fig. 4

Needs source_data containing spatial geometry, incremental energy, activity statistics and five-count decoding tables.

When `HCP_SOURCE_PACKAGE` or `--source` is supplied, the renderer copies the two
spatial inputs from that bundle into `source_data/`, creating the directory if
needed. The configured bundle must contain both files; missing inputs cause
an error. Without a source bundle, supply the files directly in `source_data/`.
Activity and decoding tables are generated using [ANALYSIS.md](../../docs/ANALYSIS.md).

Panel a displays cortical surfaces and representative geometric eigenmodes. Panel b shows individual geometric-mode contributions; panel c shows cumulative reconstruction curves for every CPC. Curve colours identify CPC number; the black dashed line is the equal-weight mean across CPC1-30. Panels d and e show activity variance and state decoding. The five-panel figure is 7.4 × 8.28 inches.

Panels b and c use each CPC's full spatial energy as the denominator. The renderer sums the real phase-snapshot QR contributions in `geometry_incremental_energy_real.npz`. Generate this file and the real activity tables with `geometry_activity.py` before plotting. Counts in b and c denote geometric modes per hemisphere. Panel d counts CPCs or geometric modes across both hemispheres; panel e counts bilateral geometric modes. Each CPC has real and imaginary coefficients but is plotted as one component. Each geometric mode supplies one real coefficient. Geometric inputs are real BOLD projections, with no Hilbert transform. Panel d uses actual residual R² against the real BOLD field; panels b/c use phase-averaged energy of real CPC snapshots.

To extend panel d to 400 CPCs using the saved training covariances, run:

```bash
python workflows/figure4_geometry/code/real_cpc_curve.py \
  --data /path/to/BASE/data --out /path/to/figure4/source_data --components 400
```

Run this after `geometry_activity.py`, whose `cpca_real_activity.csv` supplies an
independent reconstruction check. The extension uses the existing real and analytic
training covariance matrices and checks their first 200 components against the
real time-domain reconstruction. It does not change the geometric projection or
refit decoders. The renderer uses `cpca_real_activity_extended.csv` when present;
otherwise it plots the components available in `cpca_real_activity.csv`.

From the repository root:

```bash
python workflows/figure4_geometry/code/make_figure.py
```

Use prepared inputs in a disposable copy. The retained helper modules support only this current figure or supplement layout; they are not separate figure entrypoints. See the [root README](../../README.md) and [input guide](../../docs/FIGURE_INPUTS.md).
