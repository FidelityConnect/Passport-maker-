"""
Fidelity Passport Studio
A simple internal tool for processing candidate passport photos in bulk:
face-detect + crop, whiten background, auto-enhance, rename, and export as ZIP.
"""

import io
import zipfile
from pathlib import Path

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
import cv2
from rembg import remove

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

ORANGE = "#F5821F"
BLUE = "#3AB0E2"
DARK = "#2B2B2B"

# Passport photo specs per country: (width_mm, height_mm, face_height_ratio)
# face_height_ratio = target face height as a fraction of total photo height
COUNTRY_SPECS = {
    "Kenya":         {"size_mm": (51, 51), "face_ratio": 0.65},
    "Saudi Arabia":  {"size_mm": (40, 60), "face_ratio": 0.55},
    "Qatar":         {"size_mm": (40, 60), "face_ratio": 0.55},
    "UAE":           {"size_mm": (43, 55), "face_ratio": 0.60},
    "UK":            {"size_mm": (35, 45), "face_ratio": 0.65},
}

DPI = 300  # print-quality output


def mm_to_px(mm, dpi=DPI):
    return int(round((mm / 25.4) * dpi))


# ---------------------------------------------------------------------------
# Core image processing
# ---------------------------------------------------------------------------

_face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def detect_face_box(image_rgb):
    """Return (x, y, w, h) of the primary detected face in pixel coords, or None."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = _face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=6, minSize=(60, 60)
    )
    if len(faces) == 0:
        return None
    # Take the largest detected face (most likely the subject, front and center)
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return (int(x), int(y), int(w), int(h))


def whiten_background(pil_img):
    """Remove background and composite onto pure white."""
    no_bg = remove(pil_img)  # returns RGBA with transparent background
    white_bg = Image.new("RGBA", no_bg.size, (255, 255, 255, 255))
    composed = Image.alpha_composite(white_bg, no_bg)
    return composed.convert("RGB")


def auto_enhance(pil_img):
    """Light auto brightness/contrast correction."""
    img = ImageEnhance.Brightness(pil_img).enhance(1.05)
    img = ImageEnhance.Contrast(img).enhance(1.08)
    img = ImageEnhance.Sharpness(img).enhance(1.1)
    return img


def crop_to_passport(pil_img, face_box, spec):
    """Crop/resize the image so the head is centered, sized, and framed per spec."""
    img_w, img_h = pil_img.size
    fx, fy, fw, fh = face_box

    target_w_px = mm_to_px(spec["size_mm"][0])
    target_h_px = mm_to_px(spec["size_mm"][1])
    head_ratio = spec["face_ratio"]  # target crown-to-chin height as fraction of frame height

    # The face-detector box roughly spans eyebrows to chin/mouth, not the
    # full head. Estimate actual crown-to-chin span by padding above (hair,
    # forehead) and slightly below (chin/jaw).
    head_top_est = fy - 0.35 * fh
    head_bottom_est = fy + fh + 0.05 * fh
    head_h_est = head_bottom_est - head_top_est
    head_cx = fx + fw / 2

    scale = (target_h_px * head_ratio) / head_h_est
    new_w, new_h = int(img_w * scale), int(img_h * scale)
    resized = pil_img.resize((new_w, new_h), Image.LANCZOS)

    head_cx_r = head_cx * scale
    head_top_r = head_top_est * scale

    top_margin = target_h_px * 0.12  # headroom above the crown
    crop_x0 = int(head_cx_r - target_w_px / 2)
    crop_y0 = int(head_top_r - top_margin)
    crop_x1 = crop_x0 + target_w_px
    crop_y1 = crop_y0 + target_h_px

    # Pad with white if the crop goes outside image bounds
    canvas = Image.new("RGB", (target_w_px, target_h_px), (255, 255, 255))
    src_x0, src_y0 = max(crop_x0, 0), max(crop_y0, 0)
    src_x1, src_y1 = min(crop_x1, new_w), min(crop_y1, new_h)
    dst_x0, dst_y0 = src_x0 - crop_x0, src_y0 - crop_y0

    if src_x1 > src_x0 and src_y1 > src_y0:
        region = resized.crop((src_x0, src_y0, src_x1, src_y1))
        canvas.paste(region, (dst_x0, dst_y0))

    return canvas


def process_image(pil_img, country):
    spec = COUNTRY_SPECS[country]
    rgb = np.array(pil_img.convert("RGB"))
    face_box = detect_face_box(rgb)

    warnings = []
    if face_box is None:
        warnings.append("No face detected — image skipped from auto-crop, shown as-is.")
        whitened = whiten_background(pil_img.convert("RGB"))
        enhanced = auto_enhance(whitened)
        return enhanced, warnings

    fx, fy, fw, fh = face_box
    if fw < rgb.shape[1] * 0.08:
        warnings.append("Face appears small in the original photo — check quality.")

    whitened = whiten_background(pil_img.convert("RGB"))
    cropped = crop_to_passport(whitened, face_box, spec)
    enhanced = auto_enhance(cropped)
    return enhanced, warnings


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Fidelity Passport Studio", page_icon="🛂", layout="wide")

st.markdown(f"""
<style>
    .stApp {{ background-color: #FAFAFA; }}
    h1, h2, h3 {{ color: {DARK}; }}
    .stButton>button {{
        background-color: {ORANGE};
        color: white;
        border: none;
        border-radius: 6px;
        font-weight: 600;
    }}
    .stButton>button:hover {{ background-color: #d96f15; }}
    .stDownloadButton>button {{
        background-color: {BLUE};
        color: white;
        border: none;
        border-radius: 6px;
        font-weight: 600;
    }}
    .status-ok {{ color: #1a8f3c; font-weight: 600; }}
    .status-warn {{ color: #c47c00; font-weight: 600; }}
</style>
""", unsafe_allow_html=True)

col_logo, col_title = st.columns([1, 5])
with col_logo:
    logo_path = Path(__file__).parent / "assets" / "logo.jpg"
    if logo_path.exists():
        st.image(str(logo_path), width=90)
with col_title:
    st.markdown(f"<h1 style='margin-bottom:0;'>Fidelity Passport Studio</h1>", unsafe_allow_html=True)
    st.markdown(f"<p style='color:{BLUE}; margin-top:0;'>Bulk passport photo processing for candidate placements</p>", unsafe_allow_html=True)

st.divider()

# --- Controls ---------------------------------------------------------------
col1, col2 = st.columns([2, 1])
with col1:
    uploaded_files = st.file_uploader(
        "Upload candidate photos",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        help="Select up to 50 photos at a time.",
    )
with col2:
    country = st.selectbox("Passport template", list(COUNTRY_SPECS.keys()))

rename_file = st.file_uploader(
    "Optional: upload a rename sheet (.xlsx or .csv with columns 'filename' and 'name')",
    type=["xlsx", "csv"],
)

rename_map = {}
if rename_file is not None:
    try:
        if rename_file.name.endswith(".csv"):
            df = pd.read_csv(rename_file)
        else:
            df = pd.read_excel(rename_file)
        df.columns = [c.strip().lower() for c in df.columns]
        if "filename" in df.columns and "name" in df.columns:
            rename_map = dict(zip(df["filename"].astype(str), df["name"].astype(str)))
            st.success(f"Loaded {len(rename_map)} rename entries.")
        else:
            st.warning("Rename sheet must have 'filename' and 'name' columns. Ignoring.")
    except Exception as e:
        st.error(f"Could not read rename sheet: {e}")

process_btn = st.button("Process Photos", type="primary", use_container_width=False)

# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

if "results" not in st.session_state:
    st.session_state.results = []

if process_btn:
    if not uploaded_files:
        st.warning("Please upload at least one photo first.")
    else:
        st.session_state.results = []
        progress = st.progress(0, text="Starting...")
        total = len(uploaded_files)

        for i, file in enumerate(uploaded_files):
            try:
                pil_img = Image.open(file)
                processed, warnings = process_image(pil_img, country)

                base_name = Path(file.name).stem
                final_name = rename_map.get(file.name, rename_map.get(base_name, base_name))
                final_name = f"{final_name}.png"

                buf = io.BytesIO()
                processed.save(buf, format="PNG")
                buf.seek(0)

                st.session_state.results.append({
                    "name": final_name,
                    "image": processed,
                    "bytes": buf.getvalue(),
                    "warnings": warnings,
                })
            except Exception as e:
                st.session_state.results.append({
                    "name": file.name,
                    "image": None,
                    "bytes": None,
                    "warnings": [f"Failed to process: {e}"],
                })

            progress.progress((i + 1) / total, text=f"Processing {i + 1} / {total}")

        progress.empty()
        st.success(f"Done — {len(st.session_state.results)} photos processed.")

# ---------------------------------------------------------------------------
# Preview + Download
# ---------------------------------------------------------------------------

if st.session_state.results:
    st.divider()
    st.subheader("Preview")

    cols = st.columns(4)
    for idx, result in enumerate(st.session_state.results):
        with cols[idx % 4]:
            if result["image"] is not None:
                st.image(result["image"], caption=result["name"], use_container_width=True)
                if result["warnings"]:
                    for w in result["warnings"]:
                        st.markdown(f"<span class='status-warn'>⚠ {w}</span>", unsafe_allow_html=True)
                else:
                    st.markdown("<span class='status-ok'>✔ Ready</span>", unsafe_allow_html=True)
            else:
                st.error(f"{result['name']}: {result['warnings'][0]}")

    st.divider()

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for result in st.session_state.results:
            if result["bytes"] is not None:
                zf.writestr(result["name"], result["bytes"])
    zip_buf.seek(0)

    st.download_button(
        label="⬇ Download All as ZIP",
        data=zip_buf,
        file_name="PassportPhotos.zip",
        mime="application/zip",
        use_container_width=False,
    )
