#!/usr/bin/env python3
"""
Personalized topical patch prototype
====================================
Skin image  ->  pigment severity map  ->  dose map (ug/cm2 AA)  ->  halftone
print file for a monochrome laser printer loaded with microencapsulated AA toner.

Pipeline
  1. Load image, convert to CIELAB.
  2. Mask unusable pixels (border, watermark boxes, vignette, glare).
  3. Fit a smooth "normal skin" baseline (robust 2nd-order polynomial surface),
     so lighting gradients are not mistaken for pigment.
  4. Severity = how much darker than baseline each pixel is (delta L*), scaled 0..1.
  5. Dose map = clinician-set min/max dose scaled by severity.
  6. Dose -> toner coverage using a calibration curve (gray level vs dose).
  7. Halftone at printer resolution, add registration marks, save PNG/PDF at
     true physical size, and write a QC report.

RESEARCH PROTOTYPE ONLY. Not validated for clinical or consumer use.
The default calibration is a placeholder derived from the paper (see
DEFAULT_FULL_COVERAGE_DOSE_UG_CM2) and MUST be replaced by your own
measured gray-level vs mg/cm2 curve (use --calib-csv).

Usage
  python patch_prototype.py skin.jpg --width-mm 30 --out output
  python patch_prototype.py skin.jpg --width-mm 30 --calib-csv my_calibration.csv

Calibration CSV format (gray 0 = black/full toner, 255 = white/no toner):
  gray,dose_ug_cm2
  0,24.0
  64,17.5
  128,11.0
  192,5.0
  255,0
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from skimage import color

# Placeholder: paper reports 0.28 mg/cm2 of powder at RGB 0,0,0 and the powder
# (5R812S-10C-R) is ~8.63 % AA -> ~24 ug/cm2 AA at 100 % coverage.
# The paper is ambiguous on whether 0.28 is powder or AA, so MEASURE this.
DEFAULT_FULL_COVERAGE_DOSE_UG_CM2 = 0.28 * 1000 * 0.0863


# ----------------------------------------------------------------------------
# Loading and masking
# ----------------------------------------------------------------------------
def load_image(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    return np.asarray(img, dtype=np.float32) / 255.0


def build_valid_mask(lab, mm_per_px, border_mm, boxes):
    """True where a pixel may be used. Excludes border, boxes, vignette, glare."""
    h, w, _ = lab.shape
    valid = np.ones((h, w), bool)

    b = int(round(border_mm / mm_per_px)) if border_mm > 0 else 0
    if b > 0:
        valid[:b, :] = False
        valid[-b:, :] = False
        valid[:, :b] = False
        valid[:, -b:] = False

    for x0, y0, x1, y1 in boxes:
        valid[max(y0, 0):y1, max(x0, 0):x1] = False

    L = lab[..., 0]
    valid &= (L > 12) & (L < 97)  # very dark vignette / specular glare
    return valid


# ----------------------------------------------------------------------------
# Baseline (normal skin) estimation
# ----------------------------------------------------------------------------
def _poly_terms(xn, yn):
    return [np.ones_like(xn), xn, yn, xn * yn, xn ** 2, yn ** 2]


def fit_baseline(lab, valid, iters=6, k=2.5, max_samples=40000):
    """Robust 2nd-order polynomial surface per Lab channel.

    Pixels that deviate strongly (lesion, glare, hair) are iteratively excluded,
    so the surface follows normal skin and lighting gradients only.
    Returns (baseline_lab, inlier_fraction).
    """
    h, w, _ = lab.shape
    stride = max(1, int(np.sqrt(h * w / max_samples)))
    ys = np.arange(0, h, stride)
    xs = np.arange(0, w, stride)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    xn_s = gx / (w - 1) * 2 - 1
    yn_s = gy / (h - 1) * 2 - 1
    A = np.stack(_poly_terms(xn_s.ravel(), yn_s.ravel()), axis=1)
    vs = valid[gy, gx].ravel()
    Ls = lab[gy, gx, 0].ravel()

    inl = vs.copy()
    if inl.sum() < 50:
        raise RuntimeError("Too few valid pixels to estimate baseline. Check masks.")

    for _ in range(iters):
        coef, *_ = np.linalg.lstsq(A[inl], Ls[inl], rcond=None)
        res = Ls - A @ coef
        med = np.median(res[inl])
        sigma = 1.4826 * np.median(np.abs(res[inl] - med)) + 1e-6
        new_inl = vs & (np.abs(res - med) < k * sigma)
        if new_inl.sum() < 50:
            break
        inl = new_inl

    xn = (np.arange(w, dtype=np.float32) / (w - 1) * 2 - 1)[None, :].repeat(h, 0)
    yn = (np.arange(h, dtype=np.float32) / (h - 1) * 2 - 1)[:, None].repeat(w, 1)
    terms = _poly_terms(xn, yn)

    base = np.empty_like(lab)
    for c in range(3):
        vals = lab[gy, gx, c].ravel()
        coef, *_ = np.linalg.lstsq(A[inl], vals[inl], rcond=None)
        base[..., c] = sum(cf * t for cf, t in zip(coef, terms))
    return base, float(inl.sum() / max(vs.sum(), 1))


# ----------------------------------------------------------------------------
# Severity and dose
# ----------------------------------------------------------------------------
def compute_severity(lab_smooth, base, valid, full_scale_dl, auto_scale,
                     exclude_erythema, ery_da):
    dL = base[..., 0] - lab_smooth[..., 0]     # >0 means darker than baseline
    da = lab_smooth[..., 1] - base[..., 1]     # >0 means redder than baseline

    raw = np.clip(dL, 0, None)
    erythema = np.zeros_like(valid)
    if exclude_erythema:
        # Red but not much darker -> likely hemoglobin/inflammation, not pigment
        erythema = (da > ery_da) & (dL < 0.5 * full_scale_dl)
        raw[erythema] = 0

    raw[~valid] = 0
    if auto_scale:
        scale = max(float(np.percentile(raw[valid], 98)), 5.0)
    else:
        scale = float(full_scale_dl)
    sev = np.clip(raw / scale, 0, 1)
    return sev, dL, da, erythema, scale


def severity_to_dose(sev, threshold, dose_min, dose_max):
    """Below threshold -> 0. Above -> dose_min..dose_max, linear in severity."""
    active = sev >= threshold
    t = np.clip((sev - threshold) / max(1e-6, 1 - threshold), 0, 1)
    dose = np.where(active, dose_min + (dose_max - dose_min) * t, 0.0)
    return dose.astype(np.float32), active


def clean_components(sev, active, mm_per_px, min_area_mm2, keep_largest):
    """Drop tiny specks (and optionally everything but the main lesion)."""
    lab_img, n = ndi.label(active)
    if n == 0:
        return active
    idx = np.arange(1, n + 1)
    areas = ndi.sum(np.ones_like(sev), lab_img, idx) * mm_per_px ** 2
    mass = ndi.sum(sev, lab_img, idx)
    keep = areas >= min_area_mm2
    if keep_largest and keep.any():
        best = idx[np.argmax(np.where(keep, mass, -1))]
        return lab_img == best
    return np.isin(lab_img, idx[keep])


# ----------------------------------------------------------------------------
# Calibration: dose <-> toner coverage
# ----------------------------------------------------------------------------
def load_calibration(path):
    """Return (coverage[], dose[]) sorted by increasing coverage."""
    if not path:
        return (np.array([0.0, 1.0]),
                np.array([0.0, DEFAULT_FULL_COVERAGE_DOSE_UG_CM2]), True)
    grays, doses = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            grays.append(float(row["gray"]))
            doses.append(float(row["dose_ug_cm2"]))
    cov = 1.0 - np.array(grays) / 255.0
    dose = np.array(doses)
    order = np.argsort(cov)
    cov, dose = cov[order], dose[order]
    if cov[0] > 0:
        cov, dose = np.r_[0.0, cov], np.r_[0.0, dose]
    dose = np.maximum.accumulate(dose)  # enforce monotonic
    return cov, dose, False


def dose_to_coverage(dose, cal_cov, cal_dose):
    return np.interp(dose, cal_dose, cal_cov).astype(np.float32)


# ----------------------------------------------------------------------------
# Halftoning
# ----------------------------------------------------------------------------
def clustered_tile(n=8):
    """Clustered-dot threshold tile (dots grow from the cell centre).
    Clustered dots are more stable than isolated pixels on laser printers."""
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    c = (n - 1) / 2.0
    spot = np.cos(2 * np.pi * (x - c) / n) + np.cos(2 * np.pi * (y - c) / n)
    spot += 1e-3 * np.random.default_rng(0).random((n, n))  # deterministic tie-break
    order = np.argsort(np.argsort(-spot.ravel())).reshape(n, n)
    return (order + 0.5) / (n * n)


def bayer_tile(n=8):
    m = np.array([[0]])
    while m.shape[0] < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m + 0.5) / (n * n)


def halftone(cov, screen, cell):
    h, w = cov.shape
    if screen in ("clustered", "bayer"):
        tile = clustered_tile(cell) if screen == "clustered" else bayer_tile(cell)
        reps = (h // cell + 1, w // cell + 1)
        thr = np.tile(tile, reps)[:h, :w]
        return cov > thr
    if screen == "floyd":
        a = cov.astype(np.float64).copy()
        out = np.zeros((h, w), bool)
        for y in range(h):
            for x in range(w):
                old = a[y, x]
                new = 1.0 if old >= 0.5 else 0.0
                out[y, x] = new > 0.5
                err = old - new
                if x + 1 < w:
                    a[y, x + 1] += err * 7 / 16
                if y + 1 < h:
                    if x > 0:
                        a[y + 1, x - 1] += err * 3 / 16
                    a[y + 1, x] += err * 5 / 16
                    if x + 1 < w:
                        a[y + 1, x + 1] += err * 1 / 16
        return out
    raise ValueError(f"Unknown screen: {screen}")


def add_registration_marks(canvas, margin_px, dpi):
    """Crosshairs in the four corners of the margin (outside the image area)."""
    arm = int(round(1.5 / 25.4 * dpi))      # 1.5 mm arms
    th = max(1, int(round(0.15 / 25.4 * dpi)))  # 0.15 mm lines
    h, w = canvas.shape
    cx = margin_px // 2
    for (cy_, cx_) in [(cx, cx), (cx, w - 1 - cx), (h - 1 - cx, cx), (h - 1 - cx, w - 1 - cx)]:
        canvas[cy_ - th // 2: cy_ + th // 2 + 1, cx_ - arm: cx_ + arm + 1] = True
        canvas[cy_ - arm: cy_ + arm + 1, cx_ - th // 2: cx_ + th // 2 + 1] = True
    return canvas


# ----------------------------------------------------------------------------
# Preview
# ----------------------------------------------------------------------------
def save_preview(path, rgb, sev, dose, dose_max, on_canvas, dpi, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 4, figsize=(18, 4.6))
    ax[0].imshow(rgb)
    ax[0].set_title("1. Input image")
    im1 = ax[1].imshow(sev, cmap="magma", vmin=0, vmax=1)
    ax[1].set_title("2. Pigment severity (0-1)")
    plt.colorbar(im1, ax=ax[1], fraction=0.046)
    im2 = ax[2].imshow(dose, cmap="viridis", vmin=0, vmax=max(dose_max, 1e-6))
    ax[2].set_title("3. Target AA dose (ug/cm2)")
    plt.colorbar(im2, ax=ax[2], fraction=0.046)
    ax[3].imshow(~on_canvas, cmap="gray", interpolation="nearest")
    ax[3].set_title(f"4. Print file ({dpi} dpi, black = toner)")
    for a in ax:
        a.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def parse_box(s):
    parts = [int(float(v)) for v in s.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("box must be x0,y0,x1,y1 in pixels")
    return tuple(parts)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image")
    p.add_argument("--out", default="output")
    p.add_argument("--width-mm", type=float, default=30.0,
                   help="REAL physical width of the image (sets pixel scale). Default 30 is a guess!")
    p.add_argument("--dpi", type=int, default=600, help="Printer resolution (HL-2130 = 600)")
    p.add_argument("--dose-min", type=float, default=3.0, help="Min dose in active area (ug/cm2 AA)")
    p.add_argument("--dose-max", type=float, default=None,
                   help="Max dose (ug/cm2 AA); default = calibration maximum")
    p.add_argument("--threshold", type=float, default=0.15, help="Severity below this gets no dose")
    p.add_argument("--full-scale-dl", type=float, default=20.0,
                   help="Delta L* that counts as severity 1.0 (fixed scale keeps sessions comparable)")
    p.add_argument("--auto-scale", action="store_true",
                   help="Scale severity to this image's 98th percentile instead of a fixed delta L*")
    p.add_argument("--smooth-mm", type=float, default=0.4, help="Smoothing to suppress pores/hairs")
    p.add_argument("--border-mm", type=float, default=0.0, help="Ignore this width at image edges")
    p.add_argument("--mask-box", type=parse_box, action="append", default=[],
                   help="Pixel box x0,y0,x1,y1 to ignore (e.g. watermark). Repeatable.")
    p.add_argument("--exclude-erythema", action="store_true",
                   help="Do not dose red-but-not-dark areas (likely inflammation)")
    p.add_argument("--ery-da", type=float, default=6.0, help="Delta a* treated as redness")
    p.add_argument("--min-area-mm2", type=float, default=2.0,
                   help="Remove detected regions smaller than this")
    p.add_argument("--keep-largest", action="store_true",
                   help="Keep only the strongest connected region (ignores edge shading)")
    p.add_argument("--calib-csv", default=None, help="Measured gray vs dose curve")
    p.add_argument("--screen", choices=["clustered", "bayer", "floyd"], default="clustered")
    p.add_argument("--cell", type=int, default=8, help="Halftone cell size in printer pixels")
    p.add_argument("--margin-mm", type=float, default=4.0)
    p.add_argument("--no-marks", action="store_true", help="Skip registration marks")
    p.add_argument("--mirror", action="store_true", help="Mirror the print file horizontally")
    p.add_argument("--no-preview", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    warnings = []

    # 1. Load -------------------------------------------------------------
    rgb = load_image(args.image)
    h, w, _ = rgb.shape
    mm_per_px = args.width_mm / w
    height_mm = h * mm_per_px
    lab = color.rgb2lab(rgb).astype(np.float32)
    warnings.append(f"Pixel scale assumed from --width-mm={args.width_mm} "
                    f"({mm_per_px:.4f} mm/px). Use the real value from your imaging device.")

    # 2. Mask, smooth, baseline ----------------------------------------
    valid = build_valid_mask(lab, mm_per_px, args.border_mm, args.mask_box)
    sigma_px = max(0.5, args.smooth_mm / mm_per_px)
    lab_s = np.stack([ndi.gaussian_filter(lab[..., c], sigma_px) for c in range(3)], -1)
    base, inlier_frac = fit_baseline(lab_s, valid)
    if inlier_frac < 0.4:
        warnings.append("Less than 40% of pixels look like normal skin; baseline may be unreliable "
                        "(lesion fills most of the frame). Capture more surrounding normal skin.")

    # 3. Severity -------------------------------------------------------
    sev, dL, da, erythema, scale = compute_severity(
        lab_s, base, valid, args.full_scale_dl, args.auto_scale,
        args.exclude_erythema, args.ery_da)

    # 4. Calibration and dose ------------------------------------------
    cal_cov, cal_dose, is_default_cal = load_calibration(args.calib_csv)
    cal_max = float(cal_dose[-1])
    if is_default_cal:
        warnings.append(f"PLACEHOLDER calibration in use (linear, {cal_max:.1f} ug/cm2 at 100% coverage). "
                        "Measure deposited mass vs gray level and pass --calib-csv.")
    dose_max = args.dose_max if args.dose_max is not None else cal_max
    if dose_max > cal_max:
        warnings.append(f"--dose-max {dose_max} exceeds calibrated maximum {cal_max:.2f}; clamped.")
        dose_max = cal_max
    dose_min = min(args.dose_min, dose_max)

    dose, active = severity_to_dose(sev, args.threshold, dose_min, dose_max)
    active = clean_components(sev, active, mm_per_px, args.min_area_mm2, args.keep_largest)
    dose = np.where(active, dose, 0.0).astype(np.float32)

    # 5. Resample to printer grid ---------------------------------------
    width_px = int(round(args.width_mm / 25.4 * args.dpi))
    height_px = int(round(height_mm / 25.4 * args.dpi))
    dose_print = np.asarray(
        Image.fromarray(dose, mode="F").resize((width_px, height_px), Image.BILINEAR),
        dtype=np.float32)
    cov = dose_to_coverage(dose_print, cal_cov, cal_dose)

    margin_px = int(round(args.margin_mm / 25.4 * args.dpi))
    cov_c = np.pad(cov, margin_px)
    dose_c = np.pad(dose_print, margin_px)

    # 6. Halftone + marks ----------------------------------------------
    if args.screen == "floyd" and cov_c.size > 3e6:
        warnings.append("Floyd-Steinberg on a large canvas is slow in pure Python.")
    on = halftone(cov_c, args.screen, args.cell)
    if not args.no_marks and margin_px > 0:
        on = add_registration_marks(on, margin_px, args.dpi)
    if args.mirror:
        on = on[:, ::-1]
        dose_c = dose_c[:, ::-1]

    # 7. Save print files ------------------------------------------------
    print_img = Image.fromarray(np.where(on, 0, 255).astype(np.uint8), "L").convert("1")
    png_path = os.path.join(args.out, "print_file.png")
    pdf_path = os.path.join(args.out, "print_file.pdf")
    print_img.save(png_path, dpi=(args.dpi, args.dpi))
    print_img.save(pdf_path, resolution=float(args.dpi))  # prints at true size

    def heat(a, vmax):
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import cm
        return (cm.viridis(np.clip(a / max(vmax, 1e-6), 0, 1))[..., :3] * 255).astype(np.uint8)

    Image.fromarray((sev * 255).astype(np.uint8)).save(os.path.join(args.out, "severity_map.png"))
    Image.fromarray(heat(dose, dose_max)).save(os.path.join(args.out, "dose_map.png"))

    # 8. QC: does the halftone deliver the intended dose? -------------
    px_cm2 = (25.4 / args.dpi / 10.0) ** 2
    dose_on_full = cal_max
    delivered = ndi.gaussian_filter(on.astype(np.float32) * dose_on_full,
                                    sigma=0.5 / 25.4 * args.dpi)
    tgt_region = dose_c > 0
    if tgt_region.any():
        rel_err = float(np.mean(np.abs(delivered[tgt_region] - dose_c[tgt_region]))
                        / np.mean(dose_c[tgt_region]))
    else:
        rel_err = None
        warnings.append("No area exceeds the severity threshold: nothing to print.")

    clipped = float(np.mean(dose_print[dose_print > 0] > cal_max)) if (dose_print > 0).any() else 0.0
    px_area_mm2 = mm_per_px ** 2
    report = {
        "input": os.path.basename(args.image),
        "image_size_px": [w, h],
        "physical_size_mm": [round(args.width_mm, 2), round(height_mm, 2)],
        "mm_per_px": round(mm_per_px, 5),
        "print": {"dpi": args.dpi, "screen": args.screen, "cell_px": args.cell,
                  "canvas_px": [int(on.shape[1]), int(on.shape[0])]},
        "baseline_L_mean": round(float(base[..., 0][valid].mean()), 2),
        "baseline_inlier_fraction": round(inlier_frac, 3),
        "severity_full_scale_dL": round(scale, 2),
        "severity_threshold": args.threshold,
        "active_area_mm2": round(float(active.sum() * px_area_mm2), 2),
        "active_fraction_of_image": round(float(active.mean()), 4),
        "target_dose_ug_cm2": {
            "min": round(float(dose[active].min()), 2) if active.any() else 0,
            "mean_active": round(float(dose[active].mean()), 2) if active.any() else 0,
            "max": round(float(dose.max()), 2)},
        "estimated_total_AA_ug": round(float(on.sum() * px_cm2 * dose_on_full), 3),
        "halftone_dose_relative_error": None if rel_err is None else round(rel_err, 3),
        "fraction_dose_clipped_by_calibration": round(clipped, 3),
        "erythema_excluded_fraction": round(float(erythema.mean()), 4),
        "warnings": warnings,
    }
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)

    if not args.no_preview:
        title = (f"{os.path.basename(args.image)} | {args.width_mm:.0f} x {height_mm:.1f} mm | "
                 f"active {report['active_area_mm2']} mm2 | est. AA {report['estimated_total_AA_ug']} ug")
        save_preview(os.path.join(args.out, "preview.png"), rgb, sev, dose, dose_max,
                     on, args.dpi, title)

    print(json.dumps(report, indent=2))
    print(f"\nSaved to: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    sys.exit(main())
