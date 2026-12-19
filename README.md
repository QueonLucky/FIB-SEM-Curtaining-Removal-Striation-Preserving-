# FIB-SEM-Curtaining-Removal-Striation-Preserving-
A frequency-domain image-processing tool that removes **vertical curtaining artifacts** from FIB-SEM images while preserving genuine **muscle striations** (the periodic light/dark bands of sarcomeres).

## The problem

Focused-ion-beam SEM imaging often produces **curtaining**: vertical, full-height bright/dark stripes caused by uneven milling. A naive frequency filter that suppresses all stripe-like components also destroys the real striations in muscle tissue, because both look like "vertical periodic lines" to the eye.

The key insight comes from comparing a curtain-free reference image with an affected one:

| Structure | Scale (period) | Orientation | Frequency signature | Action |
|---|---|---|---|---|
| Curtaining artifact | large, 90–500 px | vertical, runs top-to-bottom | `fy ≈ 0` (0° peak) | remove |
| Muscle striations | small, < 90 px | horizontal bands | `fy ≠ 0` (±90° peak) | preserve |

The two structures are **orthogonal in the frequency domain**, so they can be separated cleanly.
<img width="1879" height="421" alt="V3_fiber_curtain" src="https://github.com/user-attachments/assets/cbd2d00f-adb3-48f2-b98f-53612d4ebee8" />

## Method

1. **Frequency wedge filter** — a mask `fx ∈ [1/P_HI, 1/P_LO]` combined with a narrow Gaussian window around `fy ≈ 0` targets only the vertical, large-scale curtain component. Small-scale horizontal striations fall outside the wedge and are untouched.
2. **Adaptive spatial mask** — built from the column-mean profile. Averaging over rows cancels the horizontal striations, leaving only vertical curtain fluctuations. The mask therefore follows the curtain only, leaves striation-rich regions weakly processed, and is exactly zero where no curtain is detected (those pixels are copied verbatim from the input).
3. **Blend** — `result = image * (1 - mask) + filtered * mask`.

On the reference data, striation energy is preserved at **98–99%** and pixels outside the detected curtain region are bit-identical to the input.

## Installation

```bash
pip install -r requirements.txt
```

Requires Python 3.8+. Dependencies: `numpy`, `scipy`, `opencv-python`, `matplotlib`, `tifffile`.

## Usage

Basic — process one image:

```bash
python decurtain.py input.tif
```

This writes to `./decurtain_out/`:

- `result.png` — the decurtained image
- `result_mask.npy` — the adaptive spatial mask
- `result_overview.png` — original / mask / result / mask profile
- `result_detail.png` — zoomed comparison of the region of interest
- `result_metrics.txt` — quantitative metrics

Common options:

```bash
# custom output directory and file prefix
python decurtain.py input.tif -o results/ --prefix sample

# supply a curtain-free reference image for extra validation
python decurtain.py input.tif --reference control.tif

# skip diagnostic figures (faster, for batch runs)
python decurtain.py input.tif --no-figures

# restrict the zoomed detail to a specific horizontal window
python decurtain.py input.tif --detail-x0 1800 --detail-x1 2600
```

## Parameters

All parameters are available as command-line flags. Defaults are tuned for the reference FIB-SEM images and are a good starting point.

| Flag | Default | Meaning |
|---|---|---|
| `--p-lo` | 90 | Lower period bound (px) of the suppressed band. **Do not lower below 90** or striations start to be damaged. |
| `--p-hi` | 500 | Upper period bound (px) of the suppressed band. |
| `--fy-scale` | 200 | Width (px) of the `fy ≈ 0` window; increase for more wavy/tilted curtains. |
| `--residual` | 0.10 | Fraction of the suppressed band kept; avoid 0 to prevent over-cleaning artifacts. |
| `--taper` | 0.30 | Softness of the frequency-band edges. |
| `--col-trend`, `--env-smooth` | 160, 120 | Scales for extracting the curtain envelope from the column profile. |
| `--pctl-lo`, `--pctl-hi` | 20, 97 | Percentiles mapping envelope strength to mask values. |
| `--mask-smooth` | 20 | Gaussian smoothing of the spatial mask. |
| `--min-mask` | 0.60 | Minimum mask strength where a curtain is detected; raise for stronger cleaning. |
| `--ripple-gate` | 0.08 | Threshold above which a column is considered to contain curtain. |

Tuning guide:

- Curtain not fully removed → increase `--min-mask` (toward 0.8) or decrease `--residual` (toward 0.05).
- Striations looking washed out → increase `--p-lo` (to 110–120) or decrease `--min-mask`.
- Wavy or tilted curtains → increase `--fy-scale` (to 300–400).
- Clean regions being modified → increase `--ripple-gate`.

## Metrics

`result_metrics.txt` reports:

- `striation_preserved_pct` — ratio of high-frequency horizontal detail after/before (higher is better, ~100% means striations intact).
- `curtain_removed_pct` — reduction of the large-scale vertical column fluctuation.
- `outside_roi_max_diff` — maximum absolute pixel change outside the mask (0 means untouched).
- `mask_coverage_pct` — fraction of pixels with strong processing.

Treat these as diagnostics; final quality should be judged visually on the output figures, especially `*_detail.png`.

## Notes on scientific use

- If the image is used in a publication, disclose the processing (algorithm and parameters) and retain the original micrographs.
- Frequency filtering alters grayscale statistics. Perform quantitative intensity measurements on the original or lightly processed images.
- This is a post-processing aid. Prevention at acquisition (lower beam current, protective Pt/C layer, aligning the milling direction with the interface) is more reliable than any correction.

## License

MIT
