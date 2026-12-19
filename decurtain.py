import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile as tf
from scipy.ndimage import gaussian_filter, gaussian_filter1d


@dataclass
class Config:
    p_lo: int = 90
    p_hi: int = 500
    fy_scale: int = 200
    residual: float = 0.10
    taper: float = 0.30
    col_trend: int = 160
    env_smooth: int = 120
    pctl_lo: int = 20
    pctl_hi: int = 97
    mask_smooth: int = 20
    min_mask: float = 0.60
    ripple_gate: float = 0.08
    metric_lo: int = 90
    metric_hi: int = 500


def sigmoid(t):
    return 1.0 / (1.0 + np.exp(-np.clip(t, -50, 50)))


def build_wedge(height, width, cfg):
    fy = np.fft.fftshift(np.fft.fftfreq(height))[:, None]
    fx = np.abs(np.fft.fftshift(np.fft.fftfreq(width)))[None, :]
    flo = 1.0 / cfg.p_hi
    fhi = 1.0 / cfg.p_lo
    s = flo * 0.4
    bx = sigmoid((fx - flo * (1 - cfg.taper)) / s) * sigmoid(
        (fhi * (1 + cfg.taper) - fx) / (fhi * cfg.taper * 0.7)
    )
    by = np.exp(-0.5 * (fy / (1.0 / cfg.fy_scale)) ** 2)
    wedge = np.clip(bx * by, 0, 1)
    wedge[(np.abs(fy) < 1.0 / (cfg.p_hi * 2)) & (fx < 1.0 / (cfg.p_hi * 2))] = 0
    return wedge


def wedge_filter(img, wedge, residual):
    spectrum = np.fft.fftshift(np.fft.fft2(img))
    gain = 1.0 - (1.0 - residual) * wedge
    return np.real(np.fft.ifft2(np.fft.ifftshift(spectrum * gain)))


def column_mask(img, cfg):
    col = img.mean(0)
    stripe = col - gaussian_filter1d(col, cfg.col_trend)
    env = gaussian_filter1d(np.abs(stripe), cfg.env_smooth)
    lo = np.percentile(env, cfg.pctl_lo)
    hi = np.percentile(env, cfg.pctl_hi)
    w = np.clip((env - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    ripple = w > cfg.ripple_gate
    w = np.where(ripple, cfg.min_mask + (1 - cfg.min_mask) * w, 0.0)
    w = gaussian_filter1d(w, cfg.mask_smooth)
    return np.broadcast_to(w[None, :], img.shape).copy(), env


def striation_amp(img):
    detail = img - gaussian_filter(img, sigma=(3, 40), mode="nearest")
    return detail.std()


def column_band_amp(img, lo, hi):
    profile = img.mean(0)
    detrended = profile - gaussian_filter1d(profile, hi / 3)
    spectrum = np.fft.rfft(detrended)
    freq = np.fft.rfftfreq(len(detrended))
    spectrum[(freq < 1 / hi) | (freq > 1 / lo)] = 0
    return np.fft.irfft(spectrum, len(detrended)).std()


def decurtain(img, cfg):
    height, width = img.shape
    wedge = build_wedge(height, width, cfg)
    filtered = wedge_filter(img, wedge, cfg.residual)
    mask, env = column_mask(img, cfg)
    out = img * (1 - mask) + filtered * mask
    return out, mask, env


def read_image(path):
    array = tf.imread(str(path))
    if array.ndim == 3:
        array = np.mean(array, axis=-1)
    return array.astype(np.float64)


def evaluate(original, result, mask, cfg):
    s0 = striation_amp(original)
    s1 = striation_amp(result)
    c0 = column_band_amp(original, cfg.metric_lo, cfg.metric_hi)
    c1 = column_band_amp(result, cfg.metric_lo, cfg.metric_hi)
    outside = mask < 1e-6
    outside_diff = np.abs(result[outside] - original[outside]).max() if outside.any() else 0
    return {
        "striation_preserved_pct": 100 * s1 / s0,
        "curtain_removed_pct": 100 * (1 - c1 / c0),
        "outside_roi_max_diff": float(outside_diff),
        "mask_coverage_pct": 100 * (mask > 0.5).mean(),
    }


def make_overview(name, original, result8, mask, env, path):
    overlay = cv2.cvtColor(result8, cv2.COLOR_GRAY2RGB)
    hot = cv2.applyColorMap((mask * 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(overlay, 0.65, hot, 0.35, 0)
    fig, ax = plt.subplots(2, 2, figsize=(18, 8))
    ax[0, 0].imshow(original, cmap="gray", vmin=80, vmax=200)
    ax[0, 0].set_title(f"{name}: original")
    ax[0, 1].imshow(overlay)
    ax[0, 1].set_title("curtain mask")
    ax[1, 0].imshow(result8, cmap="gray", vmin=80, vmax=200)
    ax[1, 0].set_title(f"{name}: result")
    ax[1, 1].plot(env, lw=1, alpha=0.7, label="ripple envelope")
    ax[1, 1].plot(mask[0] * env.max(), lw=1, label="mask strength")
    ax[1, 1].set_title("mask follows vertical curtain")
    ax[1, 1].legend(fontsize=8)
    for a in ax.ravel():
        a.axis("off")
    fig.tight_layout()
    fig.savefig(str(path), dpi=110, bbox_inches="tight")
    plt.close(fig)


def make_detail(name, original, result, path):
    fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    ax[0].imshow(original, cmap="gray", vmin=80, vmax=200)
    ax[0].set_title("original")
    ax[1].imshow(result, cmap="gray", vmin=80, vmax=200)
    ax[1].set_title("result")
    ax[2].imshow(np.abs(original - result), cmap="hot", vmin=0, vmax=40)
    ax[2].set_title("removed component")
    for a in ax.ravel():
        a.axis("off")
    fig.tight_layout()
    fig.savefig(str(path), dpi=110, bbox_inches="tight")
    plt.close(fig)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Remove FIB-SEM vertical curtaining while preserving muscle striations."
    )
    parser.add_argument("input", type=Path, help="input image (TIFF or common raster)")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("decurtain_out"))
    parser.add_argument("--prefix", default="result", help="prefix for output files")
    parser.add_argument("--reference", type=Path, default=None, help="optional curtain-free reference image")
    parser.add_argument("--detail-x0", type=int, default=None)
    parser.add_argument("--detail-x1", type=int, default=None)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--p-lo", type=int, default=90)
    parser.add_argument("--p-hi", type=int, default=500)
    parser.add_argument("--fy-scale", type=int, default=200)
    parser.add_argument("--residual", type=float, default=0.10)
    parser.add_argument("--taper", type=float, default=0.30)
    parser.add_argument("--col-trend", type=int, default=160)
    parser.add_argument("--env-smooth", type=int, default=120)
    parser.add_argument("--pctl-lo", type=int, default=20)
    parser.add_argument("--pctl-hi", type=int, default=97)
    parser.add_argument("--mask-smooth", type=int, default=20)
    parser.add_argument("--min-mask", type=float, default=0.60)
    parser.add_argument("--ripple-gate", type=float, default=0.08)
    return parser


def main():
    args = build_parser().parse_args()
    cfg = Config(
        p_lo=args.p_lo,
        p_hi=args.p_hi,
        fy_scale=args.fy_scale,
        residual=args.residual,
        taper=args.taper,
        col_trend=args.col_trend,
        env_smooth=args.env_smooth,
        pctl_lo=args.pctl_lo,
        pctl_hi=args.pctl_hi,
        mask_smooth=args.mask_smooth,
        min_mask=args.min_mask,
        ripple_gate=args.ripple_gate,
    )
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    img = read_image(args.input)
    result, mask, env = decurtain(img, cfg)
    result8 = np.clip(result, 0, 255).astype(np.uint8)

    base = args.prefix
    cv2.imwrite(str(out_dir / f"{base}.png"), result8)
    np.save(out_dir / f"{base}_mask.npy", mask)

    metrics = evaluate(img, result, mask, cfg)
    print(f"[{base}] striation preserved: {metrics['striation_preserved_pct']:.0f}%")
    print(f"[{base}] curtain removed: {metrics['curtain_removed_pct']:.0f}%")
    print(f"[{base}] outside-ROI max diff: {metrics['outside_roi_max_diff']:.0f}")

    if args.reference is not None:
        ref = read_image(args.reference)
        ref_result, _, _ = decurtain(ref, cfg)
        ref_metrics = evaluate(ref, ref_result, column_mask(ref, cfg)[0], cfg)
        print(f"[reference] striation preserved: {ref_metrics['striation_preserved_pct']:.0f}%")

    if not args.no_figures:
        make_overview(base, img, result8, mask, env, out_dir / f"{base}_overview.png")
        width = img.shape[1]
        x0 = args.detail_x0 if args.detail_x0 is not None else int(width * 0.60)
        x1 = args.detail_x1 if args.detail_x1 is not None else int(width * 0.90)
        make_detail(base, img[:, x0:x1], result[:, x0:x1], out_dir / f"{base}_detail.png")

    with open(out_dir / f"{base}_metrics.txt", "w", encoding="utf-8") as fh:
        for key, value in metrics.items():
            fh.write(f"{key}: {value:.4f}\n")


if __name__ == "__main__":
    main()
