import os
import tkinter as tk
from tkinter import filedialog
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Optional HEIC support for iPhone images
try:
    from PIL import Image
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIF_SUPPORTED = True
except ImportError:
    HEIF_SUPPORTED = False


# ==========================================
# 1. FILE DIALOG & IMAGE LOADING
# ==========================================
def ask_for_image(title="Select an image"):
    """Opens a native file dialog to choose an image file."""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    file_path = filedialog.askopenfilename(
        title=title,
        filetypes=[
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.heic *.heif"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    if not file_path:
        raise SystemExit("No image selected. Exiting.")
    return file_path


def load_image_bgr(image_path):
    """Loads standard images via OpenCV, with fallback for .HEIC files."""
    ext = os.path.splitext(image_path)[1].lower()
    if ext in (".heic", ".heif"):
        if not HEIF_SUPPORTED:
            raise ImportError("Install 'pillow' and 'pillow-heif' to open .HEIC images.")
        pil_img = Image.open(image_path).convert("RGB")
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    return img_bgr


# ==========================================
# 2. INTERACTIVE ROI & RED INTENSITY
# ==========================================
def select_roi_scaled(img_bgr, window_title, max_dim=1000):
    """
    Displays a downscaled copy of large images for comfortable ROI selection,
    then maps the selected box back to full-resolution coordinates.
    """
    h, w = img_bgr.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    display_img = cv2.resize(img_bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else img_bgr

    roi_scaled = cv2.selectROI(window_title, display_img, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()

    if roi_scaled == (0, 0, 0, 0):
        raise SystemExit("ROI selection cancelled.")

    x, y, rw, rh = [int(v / scale) for v in roi_scaled]
    return (x, y, rw, rh)


def compute_red_intensity(img_bgr, roi, mode="normalized_red"):
    """Computes red intensity from the inner 70% core of the selected ROI."""
    x, y, w, h = roi
    crop_bgr = img_bgr[y:y+h, x:x+w]

    pad_y, pad_x = int(h * 0.15), int(w * 0.15)
    core_bgr = crop_bgr[pad_y:max(pad_y+1, h-pad_y), pad_x:max(pad_x+1, w-pad_x)]

    b, g, r = cv2.mean(core_bgr)[:3]
    if mode == "raw_red":
        return r
    elif mode == "normalized_red":
        return r / (r + g + b + 1e-6)
    else:
        raise ValueError("Mode must be 'normalized_red' or 'raw_red'")


def extract_standard_curve_from_image(image_path, concentrations, mode="normalized_red"):
    """
    Prompts the user to draw an ROI box on each calibration pad in the
    standard curve image (press SPACE or ENTER to confirm each box).
    """
    img_bgr = load_image_bgr(image_path)
    intensities = []

    print("\n--- Standard Curve Calibration ---")
    print("Draw a box over each reaction pad, then press ENTER or SPACE.")

    for conc in concentrations:
        title = f"Select pad for {conc:.1f} mg/mL (press ENTER/SPACE)"
        roi = select_roi_scaled(img_bgr, title)
        val = compute_red_intensity(img_bgr, roi, mode=mode)
        intensities.append(val)
        print(f"  {conc:.1f} mg/mL -> Intensity: {val:.4f}")

    return intensities


# ==========================================
# 3. LINEAR REGRESSION MODEL & PREDICTION
# ==========================================
def fit_linear_standard_curve(concentrations, intensities):
    """Fits y = m*x + b (Intensity = m * Concentration + b) across all calibration points."""
    x_fit = np.array(concentrations, dtype=float)
    y_fit = np.array(intensities, dtype=float)

    slope, intercept = np.polyfit(x_fit, y_fit, 1)
    y_pred = slope * x_fit + intercept

    ss_res = np.sum((y_fit - y_pred) ** 2)
    ss_tot = np.sum((y_fit - np.mean(y_fit)) ** 2)
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    return slope, intercept, r_squared


def estimate_iron_concentration(unknown_intensity, slope, intercept, max_conc=1.0):
    """Inverts y = m*x + b -> x = (y - b) / m and flags out-of-range readings."""
    if abs(slope) < 1e-9:
        raise ValueError("Regression slope is zero; check calibration ROIs.")

    est_conc = (unknown_intensity - intercept) / slope

    if est_conc <= 0.0:
        return 0.0, "Below detection limit (0.0 mg/mL)"
    if est_conc >= max_conc:
        return max_conc, f"Above upper limit (>= {max_conc} mg/mL; dilute sample to quantify)"

    return float(est_conc), "Within linear range"


# ==========================================
# 4. MAIN WORKFLOW
# ==========================================
if __name__ == "__main__":
    MODE = "normalized_red"  # Switch to "raw_red" if preferred
    CONCENTRATIONS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    MAX_CONC = max(CONCENTRATIONS)

    # Step 1: Ask for the standard curve image and extract all calibration intensities
    cal_image_path = ask_for_image("Step 1: Select the Standard Curve Image")
    intensities = extract_standard_curve_from_image(
        cal_image_path,
        CONCENTRATIONS,
        mode=MODE,
    )

    # Step 2: Fit the linear regression standard curve
    slope, intercept, r2 = fit_linear_standard_curve(CONCENTRATIONS, intensities)
    print("\n--- Linear Regression Standard Curve ---")
    print(f"Equation : y = {slope:.4f}x + {intercept:.4f}")
    print(f"R^2      : {r2:.4f}")

    # Step 3: Ask for the unknown sample image and measure it
    unknown_image_path = ask_for_image("Step 2: Select the Unknown Test Strip Image")
    unknown_img = load_image_bgr(unknown_image_path)
    unknown_roi = select_roi_scaled(unknown_img, "Select Unknown Reaction Pad (press ENTER/SPACE)")
    unknown_intensity = compute_red_intensity(unknown_img, unknown_roi, mode=MODE)

    # Step 4: Estimate iron concentration
    est_conc, status = estimate_iron_concentration(
        unknown_intensity, slope, intercept, max_conc=MAX_CONC
    )

    print("\n--- Unknown Sample Result ---")
    print(f"Measured Red Intensity : {unknown_intensity:.4f}")
    print(f"Estimated Iron Conc.   : {est_conc:.3f} mg/mL ({est_conc * 1000:.0f} mg/L)")
    print(f"Status                 : {status}")

    # Step 5: Plot regression line, calibration points, and unknown reading
    x_line = np.linspace(0.0, MAX_CONC, 100)
    y_line = slope * x_line + intercept

    plt.figure(figsize=(7.5, 4.8))
    plt.plot(
        x_line, y_line, color="crimson", linewidth=2,
        label=f"Linear Fit: y = {slope:.3f}x + {intercept:.3f} ($R^2$ = {r2:.3f})"
    )
    plt.scatter(CONCENTRATIONS, intensities, color="black", zorder=5,
                label="Calibration Standards")
    plt.scatter([est_conc], [unknown_intensity], color="blue", s=100, marker="X", zorder=6,
                label=f"Unknown ({est_conc:.3f} mg/mL)")

    ylabel = "Normalized Red Intensity  R / (R + G + B)" if MODE == "normalized_red" else "Raw Red Intensity (0–255)"
    plt.xlabel("Iron Concentration (mg/mL)")
    plt.ylabel(ylabel)
    plt.title("QUANTOFIX Total Iron 1000 — Linear Regression Standard Curve")
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
