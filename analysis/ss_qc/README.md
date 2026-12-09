# Secondary-standard (SS) calibration QC

Analysis scripts for checking how well the secondary-standard flux
calibration works, and when an SS should be skipped. All scripts only read
reduced data; none modifies it.

The task: count SS fitting failures and measure their impact against other
dithers of the same field; define checks for SS stars that are fitted but
calibrate poorly (low S/N, close to the bundle edge); measure their impact;
then recommend skip criteria and implement them in the pipeline.

Interim findings are summarised below. The full write-up, with figures, is in
the shared interim report.

## Findings so far

- **Outright failures are rare; poor fits get through.** All 28
  exposure/spectrograph pairs on 260904 and all 255 in run 241022_241105 have
  `SECCOR=True`. In the v0_02 reduction the S/N < 2 skip in
  `apply_secondary_tf` did not work (fixed in `68a410b`, August 2025), so
  frame 01nov10021 (S/N 1.6) was corrected anyway. Each run has a few
  implausible fits that passed (FWHM 0.2″, β 14–117, β at the 1.0 limit).
- **Real edge stars are rare.** Across four v0_02 runs (240529_240616,
  240827_240910, 240924_241008, 241022_241105; 987 pairs) no SS star is closer
  than 1.73″ to its bundle edge, and none is inside 1.0″. The risk is
  truncation in poor seeing: A3667_T067 dither 28sep10016 is 1.83″ inside but
  at 3.0″ FWHM has `SSEDGEF` 0.61 and `SSOUTER` 0.25.
- **The free Moffat β is the main source of SS flux error.** In the
  same-exposure AAOmega/Spector flux ratio, where transparency cancels, the
  pipeline extraction scatters by 6.6% (blue) and 8.7% (red) RMS between
  dithers. The error tracks the fitted β (Spearman ρ = +0.89), which swings
  between 1.5 and 6 on the 37-core SS bundles.
- **Fixing β at the right value helps; a wrong value hurts.** Re-running the
  pipeline's own SS fit on A3716_T061 with β fixed at the night's median
  (2.79) cuts the scatter from 5.5% / 8.5% to 3.8% / 4.0%; a simplified refit
  had suggested about 2.5%. β = 3.5 or 5 is worse than leaving β free, so a
  fixed β must be measured from the data.
- **Provisional edge threshold (simulations):** skip the SS when
  `SSEDGE` < 1.0″ for a 5% tolerance (< 1.25–1.75″ for 2%). Real stars never
  come that close, so a truncation measure (`SSEDGEF` or `SSOUTER`) is the
  better candidate to keep.

Caveats: the β result and the dither-consistency analysis use one night (14
exposures in 2 fields); the four-run checks use headers and stored PSF fits
only, and the poor fits have not yet been tested against their field's other
dithers. Edge thresholds come from simulated Moffat stars.

Next: test S/N, fit-plausibility (FWHM, β) and truncation cuts against dither
consistency on 241022_241105 and A3667_T067, then keep one or two; find runs
with real SS failures for the failure-impact study.

If β is fixed, the preferred value is the night's median β from the free
fits, excluding failed fits and fits that hit a parameter limit or give an
implausible β.

`SSEDGE` uses the fitted centre at the reference wavelength. Refraction moves
the star by up to ~1″ across the blue arm at high airmass, so a star could
pass at the reference wavelength yet be closer to the edge at the blue end;
the simulations do not include this. A wavelength-aware version (minimum edge
distance along the fitted DAR/CvD centre track) is to be tested. The blue end
is noisier, so it should use the fitted track, or only wavelengths where the
star is well detected, rather than per-slice centroids. In the simulations the
fitted centre is otherwise accurate near the edge (median −0.04″), and its
errors make stars look closer to the edge, so false passes are rare (≤ 0.6%).

## Quality metrics

Computed by `dr/ss_quality.py` and written to the `FLUX_CALIBRATION` header by
`telluric.extract_secondary_standard`. None is used to skip frames yet; after
testing on real data, one (or two) will be kept.

| Key | Meaning |
| --- | --- |
| `SSEDGE` | Distance (arcsec) from the fitted centre to the bundle footprint edge (hull of good fibres grown by the core radius); > 0 inside, < 0 outside |
| `SSEDGEF` | `SSEDGE` / fitted FWHM |
| `SSPHI` | Direction of the star: 0° towards a bundle corner, 30° towards the middle of a side |
| `SSOUTER` | Fraction of the observed bundle flux in the outermost fibres |
| `SSASYM`, `SSASYMR` | Fitted-minus-light-weighted centre offset, and its radial part |
| `SSCHI2`, `SSNFIB` | PSF-fit reduced pseudo-χ²; number of good fibres |
| `SSEXSUM` | Extracted / summed bundle flux |
| `SSBETAFX` | True if β was held fixed (`ss_beta`) |

## Scripts

Run from this directory with the pipeline on the path, for example:

```bash
export PYTHONPATH=~/hector-pipeline
QC=~/hector/260904_ss_qc
python ss_census.py ~/hector/260904 --out-dir $QC
```

| Script | Input | Output |
| --- | --- | --- |
| `ss_census.py` | reduced date dir(s) or manager root(s) | `ss_census_{frames,exposures,fields}.csv`: SS outcome per frame (`ok`, `fail_low_snr`, `fail_no_tf`, `ss_fit_crash`, `short_exp`, …), and fields with a mix of good and failed dithers |
| `ss_metrics_existing.py` | `ss_census_frames.csv` | `ss_metrics_existing.csv`: the quality metrics for frames reduced before they existed, from the stored PSF fit |
| `ss_edge_scan.py` | run dir(s) holding only blue-arm `fcal.fits` | `ss_edge_scan.csv`: edge metrics, S/N, FWHM and β per exposure/spectrograph, without the census (for quick checks of many runs) |
| `ss_dither_consistency.py` | QC dir | `fig5`: per-dither `RESCALE` residuals, same-exposure spectrograph ratio, correlations |
| `ss_refit.py` | QC dir | `ss_refit*.csv`, `fig6`: free vs fixed-β refits ranked by dither-to-dither consistency |
| `ss_refit_chromatic.py` | QC dir | `fig8`: the same in 100 Å chunks (spectral shape) |
| `ss_edge_sim.py` | QC dir | `ss_edge_sim.csv`: simulated SS stars moved past the bundle edge (real H/U layouts, 260904 flux and noise); ~15 min |
| `ss_edge_thresholds.py` | QC dir | `ss_edge_*.csv`, `fig7`: provisional skip thresholds |
| `plot_ss_quality_tests.py` | — | `fig1`–`fig4`: the metrics on synthetic test stars |

Figures go to `figures/` (not tracked in git).

## Edge thresholds (fig 7)

For each simulated frame, the *extra error from position* is the flux error
minus the same method's mean error for a centred star with the same true
seeing and β. That removes the bias from assuming the wrong profile, which a
position threshold cannot fix.

The onset cut: bin the frames by the metric and, starting from the safe end
(star well inside the bundle), step towards the edge. The cut is placed at the
first bin in which fewer than 68% of frames have an extra error within the
tolerance. Frames on the unsafe side of the cut would be skipped. The dashed
line in fig 7 is this cut for the β = 2.5 fit at 2% tolerance.

## Tests

```bash
python -m pytest tests/test_ss_quality.py
```

Synthetic Moffat stars on the real 37-core H and U layouts from
`utils/Fibre_slitInfo_*.csv`.
