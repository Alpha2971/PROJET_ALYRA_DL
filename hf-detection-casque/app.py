import base64
import io
import mimetypes
import os
import random
import time
from pathlib import Path

import requests
import streamlit as st
from PIL import Image
from streamlit_paste_button import paste_image_button

API_URL = os.getenv("API_URL", "http://localhost:8000/predict")
DEMO_DIR = Path("proddemo")
LOGO_PATH = Path("logoAlyra.png")
ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

LABELS_FR = {
    "With Helmet": "Avec casque",
    "Without Helmet": "Sans casque",
}

st.set_page_config(page_title="Détection de Casque - ResNet50", layout="wide")

st.set_page_config(page_title="Détection de Casque - ResNet50", layout="wide")

st.markdown(
    """
    <style>
        html, body, [data-testid="stAppViewContainer"] {
            overflow-y: scroll !important;
            scrollbar-gutter: stable;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

def call_prediction_api(file_name: str, file_bytes: bytes, mime_type: str):
    """Envoie l'image à FastAPI et stocke le résultat en session."""
    with st.spinner("Inférence ResNet50 en cours..."):
        try:
            files = {"file": (file_name, file_bytes, mime_type)}
            t0 = time.perf_counter()
            response = requests.post(API_URL, files=files, timeout=30)
            total_time_ms = (time.perf_counter() - t0) * 1000

            if response.status_code == 200:
                st.session_state["last_result"] = {
                    "data": response.json(),
                    "total_time_ms": total_time_ms,
                }
            else:
                st.warning(f"Erreur de l'API ({response.status_code}) : {response.text}")

        except requests.exceptions.ConnectionError:
            st.error("Impossible de joindre le serveur FastAPI. Vérifiez que le conteneur backend tourne.")


def pick_random_demo_image(demo_files: list[Path]) -> Path:
    """Tire une image aléatoire différente de la précédente si possible."""
    current = st.session_state.get("demo_current_file")
    candidates = [f for f in demo_files if f != current] if len(demo_files) > 1 else demo_files
    chosen = random.choice(candidates)
    st.session_state["demo_current_file"] = chosen
    return chosen


# --- BARRE LATÉRALE : PARAMÈTRES ---
with st.sidebar:
    st.header("Paramètres de décision")
    confidence_threshold = st.slider(
        label="Seuil de confiance minimal",
        min_value=0.05,
        max_value=0.99,
        value=0.50,
        step=0.01,
        format="%0.2f",
        help="En dessous de ce seuil, la prédiction est jugée incertaine.",
    )
    st.caption(f"Seuil actif : **{confidence_threshold:.0%}**")
    st.divider()


# --- EN-TÊTE : TITRE À GAUCHE + LOGO ALYRA EN HAUT À DROITE ---
col_title, col_logo = st.columns([4, 1], vertical_alignment="center")
with col_title:
    st.title("Vérification du port du casque")
with col_logo:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=140)

mode = st.radio(
    label="Source de l'image :",
    options=[
        "Uploader une image",
        "Photo aléatoire du répertoire proddemo",
        "Coller une image (Ctrl+V)",
    ],
    horizontal=True,
)

st.divider()

image_bytes = None
image_name = None
image_mime = "image/jpeg"
trigger_auto_predict = False

# --- MODE 1 : UPLOAD MANUEL ---
if mode == "Uploader une image":
    uploaded_file = st.file_uploader("Choisissez une image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        image_name = uploaded_file.name
        image_mime = uploaded_file.type or "image/jpeg"

        if st.session_state.get("active_image_id") != f"upload_{image_name}_{len(image_bytes)}":
            st.session_state["active_image_id"] = f"upload_{image_name}_{len(image_bytes)}"
            trigger_auto_predict = True

# --- MODE 2 : RÉPERTOIRE PRODDEMO ---
elif mode == "Photo aléatoire du répertoire proddemo":
    if not DEMO_DIR.exists() or not DEMO_DIR.is_dir():
        st.error(f"Le répertoire `{DEMO_DIR}/` est introuvable dans le conteneur frontend.")
    else:
        demo_files = sorted([p for p in DEMO_DIR.iterdir() if p.suffix.lower() in ALLOWED_EXTS])

        if not demo_files:
            st.warning(f"Aucune image trouvée dans `{DEMO_DIR}/`.")
        else:
            col_btn, col_info = st.columns([1, 2], vertical_alignment="center")
            with col_btn:
                reload_clicked = st.button("Recharger une photo aléatoire", type="primary", use_container_width=True)
            with col_info:
                st.caption(f"**{len(demo_files)}** images disponibles dans `{DEMO_DIR}/`")

            if reload_clicked or "demo_current_file" not in st.session_state:
                chosen_path = pick_random_demo_image(demo_files)
                trigger_auto_predict = True
            else:
                chosen_path = st.session_state["demo_current_file"]

            if st.session_state.get("active_image_id") != f"demo_{chosen_path.name}":
                st.session_state["active_image_id"] = f"demo_{chosen_path.name}"
                trigger_auto_predict = True

            image_bytes = chosen_path.read_bytes()
            image_name = chosen_path.name
            image_mime = mimetypes.guess_type(chosen_path.name)[0] or "image/jpeg"

# --- MODE 3 : COLLER DEPUIS LE PRESSE-PAPIER (CTRL+V) ---
else:
    col_paste, col_hint = st.columns([1, 2], vertical_alignment="center")
    with col_paste:
        paste_result = paste_image_button(
            label="Depuis le presse-papier",
            key="paste_btn",
            errors="ignore",
        )
    with col_hint:
        st.caption("Appuyez directement sur **Ctrl + V** n'importe où sur la page ou cliquez sur le bouton.")

    if paste_result.image_data is not None:
        buf = io.BytesIO()
        paste_result.image_data.convert("RGB").save(buf, format="JPEG", quality=95)
        image_bytes = buf.getvalue()
        image_name = "capture_presse_papier.jpg"
        image_mime = "image/jpeg"

        paste_id = f"paste_{len(image_bytes)}_{hash(image_bytes[:512])}"
        if st.session_state.get("active_image_id") != paste_id:
            st.session_state["active_image_id"] = paste_id
            trigger_auto_predict = True

# --- AFFICHAGE PAR ONGLETS ---
if image_bytes is not None:
    if trigger_auto_predict:
        call_prediction_api(image_name, image_bytes, image_mime)

    tab_pred, tab_fmaps, tab_gradcam = st.tabs(["Prédiction", "Feature Maps", "Grad-CAM"])

    with tab_pred:
        col_img, col_res = st.columns([1, 1.4], gap="large")

        with col_img:
            image = Image.open(io.BytesIO(image_bytes))
            st.image(image, caption=f"Fichier : {image_name}", width=450)

        with col_res:
            st.subheader("Résultat de l'analyse")

            if st.session_state.get("last_result") is not None:
                data = st.session_state["last_result"]["data"]
                total_time_ms = st.session_state["last_result"]["total_time_ms"]

                conf = data["confidence"]
                probs = data["probabilities"]
                model_ms = data["inference_time_ms"]
                predicted_label = LABELS_FR.get(data["prediction"], data["prediction"])

                if conf < confidence_threshold:
                    st.warning(
                        f"**Prédiction incertaine** ({conf:.1%} < seuil de {confidence_threshold:.0%})\n\n"
                        f"Tendance détectée : **{predicted_label}** — Vérification manuelle recommandée."
                    )
                elif data["has_helmet"]:
                    st.success(f"**Casque détecté** (Confiance : **{conf:.1%}**)")
                else:
                    st.error(f"**Aucun casque détecté** (Confiance : **{conf:.1%}**)")

                st.markdown("#### Distribution des probabilités")
                for class_name, prob in probs.items():
                    label = LABELS_FR.get(class_name, class_name)
                    st.write(f"**{label}** — `{prob:.2%}`")
                    st.progress(prob)

                st.markdown("#### Performances")
                m1, m2 = st.columns(2)
                m1.metric("Inférence modèle", f"{model_ms:.1f} ms")
                m2.metric(
                    "Temps total requête",
                    f"{total_time_ms:.1f} ms",
                    delta=f"+{total_time_ms - model_ms:.1f} ms réseau",
                    delta_color="off",
                )

        with tab_fmaps:
                st.subheader("Feature Maps ResNet50 (5 étages)")
                if st.session_state.get("last_result") and st.session_state["last_result"]["data"].get("feature_maps_b64"):
                    fmaps_bytes = base64.b64decode(st.session_state["last_result"]["data"]["feature_maps_b64"])
                    st.image(fmaps_bytes, width=1500)
                else:
                    st.info("Aucune Feature Map disponible.")
        
        with tab_gradcam:
                st.subheader("Grad-CAM (zones d'attention du modèle)")
                if st.session_state.get("last_result") and st.session_state["last_result"]["data"].get("gradcam_b64"):
                    data_cam = st.session_state["last_result"]["data"]
                    gradcam_bytes = base64.b64decode(data_cam["gradcam_b64"])
                    gradcam_raw_b64 = data_cam.get("gradcam_raw_b64")
        
                    if gradcam_raw_b64:
                        col_orig, col_raw, col_cam = st.columns([1, 1, 1], gap="small")
                        with col_orig:
                            st.image(Image.open(io.BytesIO(image_bytes)), caption="Image originale", width=480)
                        with col_raw:
                            st.image(base64.b64decode(gradcam_raw_b64), caption="Grad-CAM brut (7×7)", width=480)
                        with col_cam:
                            st.image(gradcam_bytes, caption="Superposition Grad-CAM", width=480)
                    else:
                        col_orig, col_cam = st.columns([1, 1], gap="small")
                        with col_orig:
                            st.image(Image.open(io.BytesIO(image_bytes)), caption="Image originale", width=480)
                        with col_cam:
                            st.image(gradcam_bytes, caption="Superposition Grad-CAM", width=480)
                else:
                    st.info("Aucune carte Grad-CAM disponible.")


# --- PIED DE PAGE (FOOTER) ---
st.divider()
st.caption("Projet Deep Learning: Détection de la présence d’un casque (Laurent Debrois promotion Marie Curie)")
