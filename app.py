from padding_preprocessing import resize_with_padding
from pathlib import Path
import io
import json
import sqlite3
import time
from datetime import datetime

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.cm as mpl_cm
from PIL import Image, ImageOps
from torchvision import models, transforms

from tumour_localization.gradcam import generate_gradcam
from tumour_localization.bounding_box import generate_bounding_box
from models.breast_models import load_breast_models, predict_single_breast
from breast_localization import load_breast_unet, predict_breast_roi
from PIL import ImageDraw


# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "outputs" / "prediction_history.db"

def first_existing_path(candidates):
    """Return the first existing checkpoint, or the preferred first path."""
    candidates = [Path(p) for p in candidates]
    return next((p for p in candidates if p.is_file()), candidates[0])


BREAST_MODEL_DIR = ROOT / "saved_models"
BREAST_UNET_CHECKPOINT = ROOT / "saved_models" / "breast_localization" / "breast_unet_roi_best.pth"
BREAST_CHECKPOINTS = {
    "r50": BREAST_MODEL_DIR / "breast_resnet50_ivaf_stage3_improved_best.pth",
    "d512": BREAST_MODEL_DIR / "breast_densenet121_multiview_512_best.pth",
    "roi": BREAST_MODEL_DIR / "breast_roi_lesion_classifier_best.pth",
}

MODEL_CONFIG = {
    "Lung": {
        "path": first_existing_path([
            ROOT / "saved_models" / "lung" / "resnet18_224_baseline_best.pth",
            ROOT / "saved_models" / "lung" / "resnet18_224_best.pth",
            ROOT / "saved_models" / "lung" / "lung_resnet18_clean_best.pth",
            ROOT / "saved_models" / "lung_resnet18_clean_best.pth",
        ]),
        "architecture": "resnet18",
        "image_size": 224,
        "labels": ["Cancer", "NORMAL"],
        "description": "Chest X-ray classification",
    },
    "Breast": {
        "path": BREAST_CHECKPOINTS["d512"],
        "architecture": "ResNet50 IVAF + DenseNet121 Multiview + Focal DenseNet",
        "image_size": 224,
        "labels": ["BENIGN", "MALIGNANT"],
        "description": "Mammogram classification ensemble (224 / 256 / 512 model branches)",
    },
}

MAX_UPLOAD_MB = 15
CHEST_VALIDATOR_PATH = ROOT / "saved_models" / "lung" / "chest_xray_validator.pth"
CHEST_VALIDATOR_THRESHOLD = 0.80
BREAST_VALIDATOR_PATH = (
    ROOT / "breast_validator_data_v2"
    / "models"
    / "mammogram_validator_resnet18.pth"
)

BREAST_VALIDATOR_THRESHOLD = 0.44
MEAN_DEFAULT = [0.485, 0.456, 0.406]
STD_DEFAULT = [0.229, 0.224, 0.225]

(ROOT / "outputs").mkdir(parents=True, exist_ok=True)


# =========================================================
# PAGE + THEME
# =========================================================

st.set_page_config(
    page_title="CancerScan-AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "theme" not in st.session_state:
    st.session_state.theme = "Light"

dark = st.session_state.theme == "Dark"

if dark:
    bg = "#111827"
    panel = "#1f2937"
    ink = "#f3f4f6"
    muted = "#aab5c5"
    border = "#374151"
    accent = "#a5b4fc"
    hero = "#202b40"
else:
    bg = "#f5f6fb"
    panel = "#ffffff"
    ink = "#20283a"
    muted = "#667085"
    border = "#e5e7ef"
    accent = "#635bdb"
    hero = "#efefff"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    html, body, [class*="css"] {{
        font-family: 'DM Sans', sans-serif;
    }}

    .stApp {{
        background: {bg};
        color: {ink};
    }}

    [data-testid="stSidebar"] {{
        background: {panel};
        border-right: 1px solid {border};
    }}

    .block-container {{
        max-width: 1450px;
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }}

    .hero {{
        background: {hero};
        border: 1px solid {border};
        border-radius: 22px;
        padding: 27px;
        margin-bottom: 22px;
    }}

    .eyebrow {{
        color: {accent};
        text-transform: uppercase;
        letter-spacing: 2px;
        font-size: 11px;
        font-weight: 800;
    }}

    .hero h1 {{
        font-family: 'Manrope', sans-serif;
        font-size: clamp(28px, 4vw, 42px);
        color: {ink};
        margin: 8px 0;
    }}

    .hero p, .muted {{
        color: {muted};
    }}

    .card {{
        background: {panel};
        border: 1px solid {border};
        border-radius: 17px;
        padding: 19px;
        margin-bottom: 12px;
    }}

    .metric {{
        color: {muted};
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
    }}

    .metric-value {{
        color: {ink};
        font: 800 27px 'Manrope', sans-serif;
        margin-top: 7px;
    }}

    .stButton > button {{
        border-radius: 11px;
        min-height: 43px;
        font-weight: 700;
    }}

    div[data-testid="stFileUploader"] {{
        border: 1px dashed {border};
        border-radius: 15px;
        padding: 12px;
    }}

    h1, h2, h3, p, label {{
        overflow-wrap: anywhere;
    }}

    .footer {{
        color: {muted};
        text-align: center;
        font-size: 12px;
        padding-top: 25px;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# SQLITE HISTORY
# =========================================================

def connect_db():
    return sqlite3.connect(DB_PATH, timeout=10)


def initialize_db():
    with connect_db() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                module TEXT NOT NULL,
                filename TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                scores_json TEXT NOT NULL,
                inference_seconds REAL NOT NULL,
                model_path TEXT NOT NULL
            )
        """)


def save_prediction(
    module, filename, predicted_class,
    scores, inference_seconds, model_path
):
    with connect_db() as con:
        con.execute("""
            INSERT INTO predictions (
                timestamp, module, filename, predicted_class,
                scores_json, inference_seconds, model_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().astimezone().isoformat(timespec="seconds"),
            module,
            filename,
            predicted_class,
            json.dumps(scores),
            round(inference_seconds, 4),
            str(model_path),
        ))


def load_history():
    with connect_db() as con:
        return pd.read_sql_query(
            "SELECT * FROM predictions ORDER BY id DESC",
            con,
        )


initialize_db()


# =========================================================
# MODEL LOADING
# =========================================================

@st.cache_resource(show_spinner=False)
def load_model(model_path_string, architecture, module, configured_labels=None):
    path = Path(model_path_string)

    if not path.is_file():
        raise FileNotFoundError(
            f"Required checkpoint is missing: {path.name}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Only load trusted, locally generated checkpoints.
    try:
        checkpoint = torch.load(
            path, map_location=device, weights_only=True
        )
    except Exception as exc:
        raise RuntimeError(
            "Checkpoint could not be safely loaded. "
            "Verify its format and recreate it as a state_dict "
            "or a compatible weights-only checkpoint."
        ) from exc

    if not isinstance(checkpoint, dict):
        raise ValueError("Unexpected checkpoint format.")

    if "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
        labels = checkpoint.get("classes", checkpoint.get("class_names"))
        image_size = int(checkpoint.get("image_size", 224))
        mean = checkpoint.get("mean", MEAN_DEFAULT)
        std = checkpoint.get("std", STD_DEFAULT)
    else:
        state = checkpoint
        labels = None
        image_size = 224
        mean, std = MEAN_DEFAULT, STD_DEFAULT

    # State-dict-only checkpoints do not contain class names.
    # In that case, use the class order explicitly configured above.
    if not labels:
        labels = configured_labels

    if not labels:
        raise ValueError(
            "Class names are missing from the checkpoint and MODEL_CONFIG."
        )

    if architecture != "resnet18":
        raise ValueError("Unsupported configured architecture.")

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(labels))

    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()

    if module.lower() == "lung":
        preprocessing = transforms.Compose([
        transforms.Lambda(resize_with_padding),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        ])
    else:
        preprocessing = transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    return model, device, list(labels), image_size, preprocessing


@st.cache_resource(show_spinner="Loading breast classification models...")
def load_breast_ensemble():
    """Load the three breast classifiers using the cloned source architecture."""
    missing = [str(path) for path in BREAST_CHECKPOINTS.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing breast model checkpoint(s):\\n- " + "\\n- ".join(missing)
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_dict = load_breast_models(BREAST_MODEL_DIR, device)
    unavailable = [name for name, model in models_dict.items() if model is None]
    if unavailable:
        raise RuntimeError(
            "The following breast models did not load: " + ", ".join(unavailable)
        )
    return models_dict


@st.cache_resource(show_spinner="Loading experimental breast U-Net...")
def load_breast_localization_model(checkpoint_path_string):
    """Load the independently trained breast ROI U-Net checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return load_breast_unet(Path(checkpoint_path_string), device)


@st.cache_resource(show_spinner=False)
def load_chest_xray_validator(checkpoint_path_string):
    """Load the separate chest-X-ray-vs-non-chest-X-ray ResNet18 validator."""
    path = Path(checkpoint_path_string)
    if not path.is_file():
        raise FileNotFoundError(f"Chest X-ray validator checkpoint not found: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(path, map_location=device, weights_only=True)

    if not isinstance(checkpoint, dict):
        raise ValueError("Unexpected chest X-ray validator checkpoint format.")

    if "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state = checkpoint["state_dict"]
    else:
        state = checkpoint

    labels = checkpoint.get("class_names", ["chest_xray", "non_chest_xray"])
    image_size = int(checkpoint.get("image_size", 224))
    mean = checkpoint.get("mean", MEAN_DEFAULT)
    std = checkpoint.get("std", STD_DEFAULT)

    labels = list(labels)
    if set(labels) != {"chest_xray", "non_chest_xray"} or len(labels) != 2:
        raise ValueError(f"Unexpected validator class mapping: {labels}")

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(labels))
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()

    # Match the validator's training preprocessing: direct 224x224 resize.
    preprocessing = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    return model, device, labels, image_size, preprocessing


@st.cache_resource(show_spinner="Loading mammogram validator...")
def load_breast_validator(checkpoint_path_string):
    """Load the trained ResNet18 mammogram-vs-non-mammogram validator."""
    path = Path(checkpoint_path_string)
    if not path.is_file():
        raise FileNotFoundError(
            f"Mammogram validator checkpoint not found: {path}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(path, map_location=device, weights_only=True)

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Unexpected mammogram validator checkpoint format.")

    labels = list(checkpoint.get("class_names", []))
    if labels != ["mammogram", "non_mammogram"]:
        raise ValueError(
            f"Unexpected mammogram validator class order: {labels}"
        )

    image_size = int(checkpoint.get("image_size", 224))
    mean = checkpoint.get("mean", [0.5, 0.5, 0.5])
    std = checkpoint.get("std", [0.25, 0.25, 0.25])
    threshold = float(
        checkpoint.get("accept_threshold", BREAST_VALIDATOR_THRESHOLD)
    )
    positive_class = checkpoint.get("positive_class")

    if positive_class != "non_mammogram":
        raise ValueError(
            f"Unexpected validator positive class: {positive_class}"
        )
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"Invalid non-mammogram threshold: {threshold}")
    if len(mean) != 3 or len(std) != 3:
        raise ValueError("Validator mean/std must each contain three values.")

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(labels))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    preprocessing = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    return model, device, labels, preprocessing, threshold


# =========================================================
# INFERENCE
# =========================================================

def run_inference(image, model, device, labels, preprocessing):
    tensor = preprocessing(image).unsqueeze(0).to(device)

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.inference_mode():
        logits = model(tensor)

        if logits.ndim != 2 or logits.shape[1] != len(labels):
            raise ValueError("Model output does not match class labels.")

        scores = torch.softmax(logits, dim=1)[0].cpu().tolist()

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    ranked = sorted(
        zip(labels, scores),
        key=lambda item: item[1],
        reverse=True,
    )

    return ranked, elapsed


def generate_breast_gradcam(models_dict, image, device, target_class):
    """
    Grad-CAM for the DenseNet-121 single-view CC auxiliary head.
    This is a component-level explanation, not an explanation of the
    complete multi-model ensemble output.
    """
    model = models_dict.get("d512")
    if model is None:
        return None

    target_layer = model.backbone.denseblock4
    activations, gradients = [], []

    forward_hook = target_layer.register_forward_hook(
        lambda _module, _inputs, output: activations.append(output)
    )
    backward_hook = target_layer.register_full_backward_hook(
        lambda _module, _grad_input, grad_output: gradients.append(grad_output[0])
    )

    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

        with torch.enable_grad():
            features = model.backbone(tensor)
            descriptor = torch.cat([
                model.gap(features).flatten(1),
                model.gmp(features).flatten(1),
            ], dim=1)
            logits = model.cc_head(descriptor)
            score = logits[0, int(target_class)]
            score.backward()

        if not activations or not gradients:
            return None

        weights = gradients[0].detach().mean(dim=(2, 3), keepdim=True)
        cam_tensor = F.relu((weights * activations[0].detach()).sum(dim=1, keepdim=True))
        cam_tensor = F.interpolate(
            cam_tensor, size=(224, 224), mode="bilinear", align_corners=False
        )[0, 0]

        cam = cam_tensor.cpu().numpy()
        low, high = float(cam.min()), float(cam.max())
        if high - low > 1e-8:
            cam = (cam - low) / (high - low)
        else:
            cam = np.zeros_like(cam, dtype=np.float32)

        color_map = (mpl_cm.get_cmap("magma")(cam)[..., :3] * 255).astype(np.uint8)
        heatmap = Image.fromarray(color_map).resize(
            image.size, Image.Resampling.BILINEAR
        )
        overlay = Image.blend(image.convert("RGB"), heatmap.convert("RGB"), alpha=0.40)

        return {
            "cam": cam,
            "heatmap": heatmap,
            "overlay": overlay,
            "component": "DenseNet121 CC auxiliary head",
        }
    finally:
        forward_hook.remove()
        backward_hook.remove()


def set_navigation_page(page_name):
    st.session_state["nav_page"] = page_name



# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown("## 🩺 CancerScan-AI")
    st.caption("AI-Powered Medical Image Analysis")
    st.divider()

    st.markdown("### Appearance")
    theme_choice = st.radio(
        "Choose theme",
        ["Light", "Dark"],
        index=0 if st.session_state.theme == "Light" else 1,
        horizontal=True,
        label_visibility="collapsed",
    )

    if theme_choice != st.session_state.theme:
        st.session_state.theme = theme_choice
        st.rerun()

    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Home Dashboard"

    page = st.radio(
        "Navigation",
        [
            "Home Dashboard",
            "Breast Detection",
            "Lung Detection",
            "Detection History",
            "Model Information",
            "About",
        ],
        key="nav_page",
    )

    st.divider()


# =========================================================
# HEADER
# =========================================================

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">Medical AI Research Workspace</div>
        <h1>CancerScan-AI</h1>
        <p>
            Breast mammogram and lung chest X-ray detection in one workspace.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# DASHBOARD
# =========================================================

if page == "Home Dashboard":
    history = load_history()

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            f'<div class="card"><div class="metric">'
            f'Detection Modules</div><div class="metric-value">2</div>'
            f'<p class="muted">Breast and lung</p></div>',
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            f'<div class="card"><div class="metric">'
            f'Detections Saved</div><div class="metric-value">'
            f'{len(history)}</div><p class="muted">'
            f'Persistent local history</p></div>',
            unsafe_allow_html=True,
        )

    with c3:
        latest = (
            f"{history.iloc[0]['inference_seconds']:.3f} s"
            if not history.empty else "—"
        )
        st.markdown(
            f'<div class="card"><div class="metric">'
            f'Latest Detection Time</div><div class="metric-value">'
            f'{latest}</div><p class="muted">'
            f'Measured model inference</p></div>',
            unsafe_allow_html=True,
        )

    st.subheader("Choose a detection module")
    a, b = st.columns(2)

    with a:
        st.markdown(
            '<div class="card"><h3>🫁 Lung Detection</h3>'
            '<p class="muted">Chest X-ray detection using '
            'the configured ResNet18 checkpoint.</p></div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Open Lung Module",
            use_container_width=True,
            on_click=set_navigation_page,
            args=("Lung Detection",),
        )

    with b:
        st.markdown(
            '<div class="card"><h3>🎗️ Breast Detection</h3>'
            '<p class="muted">Mammogram detection using the breast model pipeline.</p></div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Open Breast Module",
            use_container_width=True,
            on_click=set_navigation_page,
            args=("Breast Detection",),
        )

    st.subheader("Recent detections")
    if history.empty:
        st.info("No detections recorded yet.")
    else:
        st.dataframe(
            history[[
                "timestamp", "module", "filename",
                "predicted_class", "inference_seconds"
            ]].head(5).rename(columns={"predicted_class": "detected_class"}),
            use_container_width=True,
            hide_index=True,
        )



# =========================================================
# BREAST AND LUNG MODULES
# =========================================================

elif page in ("Breast Detection", "Lung Detection"):
    module = "Breast" if page == "Breast Detection" else "Lung"
    cfg = MODEL_CONFIG[module]

    st.subheader(
        f"{'🎗️' if module == 'Breast' else '🫁'} "
        f"{module} Image Analysis"
    )
    st.caption(cfg["description"])

    if not cfg["path"].is_file() and module != "Breast":
        st.error(
            f"The configured {module.lower()} model is not available. "
            f"Expected filename: `{cfg['path'].name}`"
        )

        if module == "Breast":
            st.warning(
                "Update MODEL_CONFIG with the real breast checkpoint, "
                "architecture, input size, and class mapping. The "
                "breast model must be verified before enabling detections."
            )
        else:
            st.info(
                "Train the ResNet18 baseline first, or place its "
                "compatible checkpoint at the configured path."
            )

        st.stop()

    breast_models = None
    if module == "Breast":
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            breast_models = load_breast_ensemble()
            labels = ["BENIGN", "MALIGNANT"]
            image_size = 224
            model = None
            preprocessing = None
        except Exception as exc:
            st.error("The breast classification ensemble could not be loaded.")
            st.caption(str(exc))
            st.stop()
    else:
        try:
            model, device, labels, image_size, preprocessing = load_model(
                str(cfg["path"]),
                cfg["architecture"],
                module,
                cfg["labels"]
            )
        except Exception as exc:
            st.error(
                "The model could not be loaded. Check the checkpoint "
                "format, class names, architecture, and configuration."
            )
            st.caption(str(exc))
            st.stop()

    st.caption(
        f"Device: {device} · Input: {image_size} × {image_size} · "
        f"Classes: {', '.join(labels)}"
    )

    upload = st.file_uploader(
        f"Upload {module.lower()} image",
        type=["png", "jpg", "jpeg"],
        key=f"upload_{module}",
        help="Maximum file size: 15 MB.",
    )

    if upload is not None:

        if len(upload.getvalue()) > MAX_UPLOAD_MB * 1024 * 1024:
            st.error("Image exceeds the 15 MB upload limit.")
            st.stop()

        try:
            image = ImageOps.exif_transpose(
                Image.open(io.BytesIO(upload.getvalue()))
            ).convert("RGB")
        except Exception:
            st.error("This file could not be decoded as an image.")
            st.stop()

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                image,
                caption=f"Uploaded image · {image.width} × {image.height}",
                width=280,
            )

        with col2:
            if module.lower() == "lung":
                preview = resize_with_padding(image)
            else:
                # 224px padded preview for display only. The trained breast
                # classifiers keep their own checkpoint-specific 224/256/512 inputs.
               preview = resize_with_padding(image)

            st.image(
                preview,
                caption=(
                    "224 × 224 padded preview"
                    if module == "Breast"
                    else f"Model preview · {image_size} × {image_size}"
                ),
                width=280,
            )

        if st.button(
            f"Detect {module} Cancer",
            type="primary",
            use_container_width=True,
            key=f"analyze_{module}",
        ):

            # Lung uploads must pass chest X-ray validation first.
            if module == "Lung":
                try:
                    with st.spinner("Checking whether this is a chest X-ray..."):
                        (
                            validator_model,
                            validator_device,
                            validator_labels,
                            validator_size,
                            validator_preprocessing,
                        ) = load_chest_xray_validator(str(CHEST_VALIDATOR_PATH))

                        validator_results, validator_elapsed = run_inference(
                            image,
                            validator_model,
                            validator_device,
                            validator_labels,
                            validator_preprocessing,
                        )

                    validator_scores = dict(validator_results)
                    chest_score = validator_scores.get("chest_xray", 0.0)

                    st.subheader("Chest X-ray Validation")
                    st.write(f"Chest X-ray score: **{chest_score:.2%}**")
                    st.progress(float(chest_score))

                    if chest_score < CHEST_VALIDATOR_THRESHOLD:
                        st.error(
                            "Image not accepted. Please upload a chest X-ray. "
                            "The lung cancer classifier was not run."
                        )
                        st.caption(
                            f"Validator threshold: {CHEST_VALIDATOR_THRESHOLD:.0%}. "
                            "Images below this threshold are rejected or treated "
                            "as uncertain. This experimental validator is not a "
                            "guaranteed medical image detector."
                        )
                        st.stop()

                    st.success(
                        f"Chest X-ray accepted by the experimental validator "
                        f"({chest_score:.2%}). Proceeding to the lung classifier."
                    )

                except Exception as exc:
                    st.error("Chest X-ray validation could not be completed.")
                    st.caption(str(exc))
                    st.stop()

            # Breast uploads must pass the mammogram validator before
            # predict_single_breast() or any breast localization is executed.
            if module == "Breast":
                try:
                    with st.spinner("Checking whether this is a mammogram..."):
                        (
                            validator_model,
                            validator_device,
                            validator_labels,
                            validator_preprocessing,
                            validator_threshold,
                        ) = load_breast_validator(str(BREAST_VALIDATOR_PATH))

                        validator_results, validator_elapsed = run_inference(
                            image,
                            validator_model,
                            validator_device,
                            validator_labels,
                            validator_preprocessing,
                        )

                    validator_scores = dict(validator_results)
                    mammogram_score = float(
                        validator_scores.get("mammogram", 0.0)
                    )
                    non_mammogram_score = float(
                        validator_scores.get("non_mammogram", 0.0)
                    )

                    st.subheader("Mammogram Image Validation")
                    st.write(f"Mammogram score: **{mammogram_score:.2%}**")
                    st.write(
                        f"Non-mammogram score: **{non_mammogram_score:.2%}**"
                    )
                    st.progress(max(0.0, min(1.0, mammogram_score)))

                    if non_mammogram_score >= validator_threshold:
                        st.error(
                            "Image rejected. Please upload a mammogram image. "
                            "Breast cancer classification was not run."
                        )
                        st.caption(
                            f"Non-mammogram rejection threshold: "
                            f"{validator_threshold:.0%}."
                        )
                        st.stop()

                    st.success(
                        "Image passed the mammogram validator. "
                        "Proceeding to breast image analysis."
                    )

                except Exception as exc:
                    st.error("Mammogram validation could not be completed.")
                    st.caption(str(exc))
                    st.stop()

            breast_result = None
            breast_localization_result = None
            breast_localization_error = None
            component_probs = {}
            with st.spinner("Running detection..."):
                try:
                    if module == "Breast":
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        inference_start = time.perf_counter()

                        breast_result = predict_single_breast(
                            image=image,
                            models_dict=breast_models,
                            device=device,
                            use_tta=True,
                            optimal_threshold=0.4910,
                        )

                        # Run the U-Net as a separate experimental segmentation task.
                        # A localization failure must not discard a valid classifier output.
                        try:
                            unet_model, unet_size, _unet_checkpoint = (
                                load_breast_localization_model(str(BREAST_UNET_CHECKPOINT))
                            )
                            breast_localization_result = predict_breast_roi(
                                image=image,
                                model=unet_model,
                                device=device,
                                image_size=unet_size,
                                threshold=0.5,
                                min_component_area=64,
                            )
                        except Exception as localization_exc:
                            breast_localization_error = str(localization_exc)

                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        elapsed = time.perf_counter() - inference_start

                        labels = breast_result["classes"]
                        results = list(zip(labels, breast_result["probs"]))
                        predicted_class = breast_result["prediction"]
                        component_probs = breast_result.get("component_probs", {})
                        target_index = (
                            labels.index(predicted_class)
                            if predicted_class in labels else 1
                        )
                        try:
                            gradcam_result = generate_breast_gradcam(
                                breast_models, image, device, target_index
                            )
                        except Exception:
                            # Keep the classifier result even if explanation fails.
                            gradcam_result = None

                    else:
                        results, elapsed = run_inference(
                            image,
                            model,
                            device,
                            labels,
                            preprocessing
                        )

                        predicted_class = results[0][0]
                        gradcam_result = None
                        predicted_label = predicted_class.strip().casefold()

                        # Keep the existing lung Grad-CAM behavior.
                        if module == "Lung" and predicted_label == "cancer":
                            gradcam_tensor = (
                                preprocessing(image)
                                .unsqueeze(0)
                                .to(device)
                            )
                            target_index = labels.index(predicted_class)
                            gradcam_result = generate_gradcam(
                                model=model,
                                input_tensor=gradcam_tensor,
                                original_image=image,
                                target_class=target_index,
                            )

                except Exception as exc:
                    st.error(
                        "Detection failed. Verify the checkpoint, preprocessing, "
                        "and Grad-CAM code."
                    )
                    st.caption(str(exc))
                    st.stop()

            top_score = max(float(score) for _, score in results)

            st.session_state["last_result"] = {
                "module": module,
                "filename": Path(upload.name).name,
                "predicted_class": predicted_class,
                "scores": dict(results),
                "elapsed": elapsed,
                "gradcam": gradcam_result,
                "component_probs": component_probs,
                "breast_localization": breast_localization_result,
                "breast_localization_error": breast_localization_error,
                "risk_level": (
                    breast_result.get("risk_level") if breast_result else None
                ),
                "recommendation": (
                    breast_result.get("recommendation") if breast_result else None
                ),
                "original_image": image.copy(),
            }

            try:
                save_prediction(
                    module=module,
                    filename=Path(upload.name).name,
                    predicted_class=predicted_class,
                    scores=dict(results),
                    inference_seconds=elapsed,
                    model_path=cfg["path"],
                )

            except sqlite3.Error:
                st.error(
                    "Detection completed, but history could not be saved."
                )
                st.stop()

            st.success("Detection completed and history saved.")

        last = st.session_state.get("last_result")

        if last and last["module"] == module:

            st.divider()
            st.subheader("Detection Result")

            st.markdown(
                f'<div class="card"><div class="metric">'
                f'Detection output · {module}</div>'
                f'<h2>{last["predicted_class"]}</h2>'
                f'<p class="muted">Highest model score: '
                f'{max(last["scores"].values()):.2%}</p>'
                f'<p class="muted">Inference time: '
                f'{last["elapsed"]:.3f} seconds</p></div>',
                unsafe_allow_html=True,
            )

            st.markdown("#### Class scores")

            for label, score in last["scores"].items():
                st.write(f"**{label}** — {score:.2%}")
                st.progress(float(score))

            if module == "Breast":
                if last.get("risk_level"):
                    st.markdown(
                        f"**Model risk heuristic:** `{last['risk_level']}`"
                    )
                st.caption(
                    "This is an experimental model output, not a BI-RADS "
                    "assessment or clinical diagnosis."
                )
                if last.get("component_probs"):
                    with st.expander("Breast ensemble component probabilities"):
                        for model_name, probability in last["component_probs"].items():
                            value = float(probability)
                            st.write(
                                f"**{model_name}:** {value:.2%} malignant probability"
                            )
                            st.progress(max(0.0, min(1.0, value)))

                st.divider()
                st.subheader("Breast Grad-CAM")
                if last.get("gradcam") is None:
                    st.info("Grad-CAM could not be generated for the DenseNet component.")
                else:
                    cam_result = last["gradcam"]
                    cam_col1, cam_col2 = st.columns(2)
                    with cam_col1:
                        st.image(
                            cam_result["heatmap"],
                            caption="Grad-CAM heatmap · DenseNet121 component",
                            width=280,
                        )
                    with cam_col2:
                        st.image(
                            cam_result["overlay"],
                            caption="Grad-CAM overlay",
                            width=280,
                        )

                    boxed_cam, cam_size = generate_bounding_box(
                        cam_result["cam"],
                        last["original_image"],
                        threshold=0.60,
                    )
                    if boxed_cam is not None:
                        st.image(
                            boxed_cam,
                            caption="Grad-CAM activation bounding box",
                            width=280,
                        )
                        cam_size_cols = st.columns(3)
                        cam_size_cols[0].metric("Box width", f"{cam_size['width_pixels']} px")
                        cam_size_cols[1].metric("Box height", f"{cam_size['height_pixels']} px")
                        cam_size_cols[2].metric("Box area", f"{cam_size['area_pixels']:,} px²")
                    else:
                        st.info("No activation box was generated from this heatmap.")

                    st.caption(
                        "Grad-CAM is generated from the DenseNet121 CC auxiliary head, "
                        "not from the complete ensemble. Box dimensions are image pixels."
                    )

                st.divider()
                st.subheader("Breast Region Localization")

                if last.get("breast_localization_error"):
                    st.error("Breast ROI segmentation could not be generated.")
                    st.caption(last["breast_localization_error"])
                elif last.get("breast_localization") is None:
                    st.info("No breast ROI output is available for this detection.")
                else:
                    loc = last["breast_localization"]
                    loc_col1, loc_col2 = st.columns(2)
                    with loc_col1:
                        st.image(
                            loc["mask"],
                            caption="U-Net mask",
                            width=280,
                        )
                    with loc_col2:
                        st.image(
                            loc["overlay"],
                            caption="ROI overlay",
                            width=280,
                        )

                    if loc.get("boxes"):
                        boxed = last["original_image"].convert("RGB").copy()
                        draw = ImageDraw.Draw(boxed)
                        box_metrics = []
                        for box_index, box in enumerate(loc["boxes"], start=1):
                            x1, y1, x2, y2 = [int(v) for v in box]
                            draw.rectangle((x1, y1, x2, y2), outline=(255, 40, 40), width=3)
                            box_metrics.append((box_index, max(0, x2 - x1), max(0, y2 - y1)))
                        st.image(
                            boxed,
                            caption=f"ROI bounding boxes · {len(loc['boxes'])} candidate region(s)",
                            width=320,
                        )
                        for box_index, box_width, box_height in box_metrics:
                            st.write(f"**Region {box_index}**")
                            dim_cols = st.columns(3)
                            dim_cols[0].metric("Width", f"{box_width} px")
                            dim_cols[1].metric("Height", f"{box_height} px")
                            dim_cols[2].metric("Area", f"{box_width * box_height:,} px²")
                    else:
                        st.info("No connected ROI region passed the configured threshold.")

                    st.caption(
                        "ROI box dimensions are reported in pixels on the uploaded image."
                    )

            # =================================================
            # GRAD-CAM AND APPROXIMATE LOCALIZATION
            # Display only when the detected class is Cancer.
            # =================================================

            if module == "Lung":

                predicted_label = (
                    last["predicted_class"].strip().casefold()
                )

                if predicted_label == "normal":
                    st.info(
                        "Detection is NORMAL. Grad-CAM heatmap and "
                        "approximate bounding box are not displayed."
                    )

                elif predicted_label == "cancer":

                    if last.get("gradcam") is None:
                        st.warning(
                            "Cancer detection completed, but Grad-CAM could not "
                            "be generated. Check the Grad-CAM implementation."
                        )

                    else:
                        st.divider()
                        st.subheader("Grad-CAM Explainability")

                        st.caption(
                            "The heatmap highlights image regions that influenced "
                            "the Cancer classification. It is not a verified tumour "
                            "location, segmentation mask, or tumour measurement."
                        )

                        cam_col1, cam_col2 = st.columns(2)

                        with cam_col1:
                            st.image(
                                last["gradcam"]["heatmap"],
                                caption="Grad-CAM heatmap",
                                width=280,
                            )

                        with cam_col2:
                            st.image(
                                last["gradcam"]["overlay"],
                                caption="Heatmap overlay on original X-ray",
                                width=280,
                            )

                        if "cam" in last["gradcam"]:

                            boxed_image, size_info = generate_bounding_box(
                                last["gradcam"]["cam"],
                                last["original_image"],
                                threshold=0.85
                            )

                            st.subheader(
                                "Approximate Activation Region"
                            )

                            st.caption(
                                "This box represents a high Grad-CAM activation "
                                "region. It is not a confirmed tumour boundary "
                                "or clinical measurement."
                            )

                            if boxed_image is None:
                                st.warning(
                                    "No significant activation region found."
                                )

                            else:
                                st.image(
                                    boxed_image,
                                    caption=(
                                        "Approximate Grad-CAM activation "
                                        "bounding box"
                                    ),
                                    width=280,
                                )

                                size_col1, size_col2, size_col3 = st.columns(3)

                                size_col1.metric(
                                    "Box width",
                                    f"{size_info['width_pixels']} px"
                                )

                                size_col2.metric(
                                    "Box height",
                                    f"{size_info['height_pixels']} px"
                                )

                                size_col3.metric(
                                    "Box area",
                                    f"{size_info['area_pixels']:,} px²"
                                )

                        else:
                            st.warning(
                                'Raw Grad-CAM values are missing. Add '
                                '"cam": cam to the return dictionary '
                                'in tumour_localization/gradcam.py.'
                            )

                else:
                    st.info(
                        "Grad-CAM display is currently enabled only for "
                        "the Cancer class. Detected class: "
                        f"{last['predicted_class']}"
                    )




# =========================================================
# HISTORY
# =========================================================

elif page == "Detection History":
    st.subheader("📋 Detection History")
    st.caption("Stored locally. Uploaded image files are not saved in the history.")

    history = load_history()

    if history.empty:
        st.info("No detection history available yet.")
    else:
        display = history.drop(columns=["scores_json", "model_path"]).rename(
            columns={"predicted_class": "detected_class"}
        )
        st.dataframe(display, use_container_width=True, hide_index=True)

        st.download_button(
            "Download Detection History as CSV",
            data=display.to_csv(index=False).encode("utf-8"),
            file_name="cancerscan_detection_history.csv",
            mime="text/csv",
        )

        with st.expander("View saved class scores"):
            for _, row in history.iterrows():
                st.write(
                    f"**{row['timestamp']} · {row['module']} · "
                    f"{row['filename']}**"
                )
                st.json(json.loads(row["scores_json"]))

        if st.button("Delete All History", type="secondary"):
            with connect_db() as con:
                con.execute("DELETE FROM predictions")
            st.success("Detection history deleted.")
            st.rerun()


# =========================================================
# MODEL INFORMATION
# =========================================================

elif page == "Model Information":
    st.subheader("Model Information")

    for module, cfg in MODEL_CONFIG.items():
        exists = cfg["path"].is_file()

        with st.expander(f"{module} · {cfg['architecture']}"):
            st.write("**Architecture:**", cfg["architecture"])
            st.write("**Input size:**", f"{cfg['image_size']} × {cfg['image_size']}")
            st.write("**Configured classes:**", ", ".join(cfg["labels"]))
            st.write("**Checkpoint available:**", "Yes" if exists else "No")
            st.write("**Model file:**", cfg["path"].name)

            if not exists:
                st.warning("No compatible checkpoint found at the configured path.")

# =========================================================
# ABOUT
# =========================================================

elif page == "About":
    st.subheader("About CancerScan-AI")

    st.markdown("""
    CancerScan-AI is an educational and research-oriented application
    for image classification experiments.

    **Technology stack**
    - Python and Streamlit
    - PyTorch and Torchvision
    - Pillow for image handling
    - Pandas for detection history

    **Privacy**
    - Uploaded image contents are not stored in the history database.
    - History records contain filenames, detected classes, scores,
      timestamps, model paths, and inference durations.
    - Detection history is stored locally in the project's `outputs` directory.
    """)

    st.warning(
        "Research and educational use only. This application is not a "
        "medical diagnostic device. AI-generated results must not be used "
        "independently to make medical decisions. Consult a qualified "
        "healthcare professional."
    )


st.markdown(
    '<div class="footer">CancerScan-AI · '
    'Not for clinical diagnosis</div>',
    unsafe_allow_html=True,
)
