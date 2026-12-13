import base64
import io
import os
import time
from contextlib import asynccontextmanager

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageDraw, ImageFont

ml_models = {}

MODEL_PATH = "resnet50_helmet_classifier.keras"
CLASSES = ["With Helmet", "Without Helmet"]

STAGE_LABELS = [
    ("Étage 1 : bords, couleurs", "112×112, 64 canaux"),
    ("Étage 2 : textures simples", "56×56, 256 canaux"),
    ("Étage 3 : motifs", "28×28, 512 canaux"),
    ("Étage 4 : parties d'objets", "14×14, 1024 canaux"),
    ("Étage 5 : concepts haut niveau", "7×7, 2048 canaux"),
]


def _encode_pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _apply_viridis(norm_2d: np.ndarray) -> np.ndarray:
    t = np.clip(norm_2d.astype(np.float32) / 255.0, 0.0, 1.0)
    r = np.clip(255.0 * (0.267 + t * (-0.127 + t * (2.310 - 1.457 * t))), 0, 255).astype(np.uint8)
    g = np.clip(255.0 * (0.004 + t * (1.396 - 0.495 * t)), 0, 255).astype(np.uint8)
    b = np.clip(255.0 * (0.329 + t * (1.425 - 1.611 * t)), 0, 255).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def _apply_jet_colormap(heatmap: np.ndarray) -> np.ndarray:
    h = np.clip(heatmap, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * h - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * h - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * h - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def _call_layer_safe(layer, tensor):
    try:
        return layer(tensor, training=False)
    except TypeError:
        return layer(tensor)


def _select_5_stage_outputs(layers_list):
    target_sizes = [112, 56, 28, 14, 7]
    selected = {}
    for layer in layers_list:
        try:
            shape = layer.output.shape
            if len(shape) == 4 and shape[1] in target_sizes:
                selected[int(shape[1])] = layer.output
        except Exception:
            continue
    return [selected[s] for s in target_sizes if s in selected]


def _build_explainability_models(model: tf.keras.Model):
    backbone = None
    backbone_idx = None
    for idx, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model) and any(
            isinstance(sub, tf.keras.layers.Conv2D) for sub in layer.layers
        ):
            backbone = layer
            backbone_idx = idx
            break

    if backbone is not None:
        conv_layers = [l for l in backbone.layers if isinstance(l, tf.keras.layers.Conv2D)]
        last_conv = conv_layers[-1]
        stage_outputs = _select_5_stage_outputs(backbone.layers) or [conv_layers[0].output]

        stages_extractor = tf.keras.Model(inputs=backbone.input, outputs=stage_outputs)
        backbone_to_last_conv = tf.keras.Model(inputs=backbone.input, outputs=last_conv.output)
        pre_layers = [
            l for l in model.layers[:backbone_idx]
            if not isinstance(l, tf.keras.layers.InputLayer)
        ]
        head_layers = model.layers[backbone_idx + 1 :]

        def forward_explain(x_tensor: tf.Tensor):
            # 1. Prédiction exacte via le modèle complet (identique au notebook)
            out_exact = model(x_tensor, training=False)

            # 2. Extraction des Feature Maps et gradients Grad-CAM
            h = x_tensor
            for layer in pre_layers:
                h = _call_layer_safe(layer, h)

            stage_fmaps = stages_extractor(h, training=False)
            if not isinstance(stage_fmaps, list):
                stage_fmaps = [stage_fmaps]

            with tf.GradientTape() as tape:
                conv_out = backbone_to_last_conv(h, training=False)
                tape.watch(conv_out)
                out = conv_out
                for head_layer in head_layers:
                    out = _call_layer_safe(head_layer, out)
                if out.shape[-1] == 1:
                    target = out[:, 0] if out[0, 0] >= 0.5 else (1.0 - out[:, 0])
                else:
                    pred_idx = tf.argmax(out[0])
                    target = out[:, pred_idx]

            grads = tape.gradient(target, conv_out)
            return out_exact, stage_fmaps, conv_out, grads

        return forward_explain

    conv_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.Conv2D)]
    last_conv = conv_layers[-1]
    stage_outputs = _select_5_stage_outputs(model.layers) or [conv_layers[0].output]

    explain_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[stage_outputs, last_conv.output, model.output],
    )

    def forward_explain_flat(x_tensor: tf.Tensor):
        out_exact = model(x_tensor, training=False)
        with tf.GradientTape() as tape:
            stage_fmaps, conv_out, out = explain_model(x_tensor, training=False)
            tape.watch(conv_out)
            if out.shape[-1] == 1:
                target = out[:, 0] if out[0, 0] >= 0.5 else (1.0 - out[:, 0])
            else:
                pred_idx = tf.argmax(out[0])
                target = out[:, pred_idx]
        grads = tape.gradient(target, conv_out)
        return out_exact, stage_fmaps, conv_out, grads

    return forward_explain_flat


def generate_visualizations(
    orig_image: Image.Image,
    filename: str,
    predicted_class: str,
    confidence: float,
    stage_fmaps_list: list[np.ndarray],
    conv_out: np.ndarray,
    grads: np.ndarray,
) -> tuple[str, str]:
    n_stages = len(stage_fmaps_list)
    n_cols = 8
    tile_size = 112
    col_gap = 18
    row_gap = 28
    left_margin = 20
    top_margin = 65
    orig_gap = 32

    canvas_w = left_margin + tile_size + orig_gap + n_cols * tile_size + (n_cols - 1) * col_gap + 20
    canvas_h = top_margin + n_stages * (tile_size + row_gap) + 10
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    title_l1 = f"Feature maps ResNet50 — {predicted_class} / {filename}"
    title_l2 = f"Prédiction : {predicted_class} ({confidence:.0%})"
    draw.text((canvas_w // 2 - len(title_l1) * 3, 12), title_l1, fill=(15, 15, 15), font=font)
    draw.text((canvas_w // 2 - len(title_l2) * 3, 28), title_l2, fill=(15, 15, 15), font=font)

    orig_thumb = orig_image.convert("RGB").resize((tile_size, tile_size), Image.Resampling.BILINEAR)

    for row_idx, fmap_batch in enumerate(stage_fmaps_list):
        fmap = fmap_batch[0]
        y_top = top_margin + row_idx * (tile_size + row_gap)

        if row_idx < len(STAGE_LABELS):
            l1, l2 = STAGE_LABELS[row_idx]
        else:
            l1, l2 = f"Étage {row_idx + 1}", f"{fmap.shape[0]}×{fmap.shape[1]}, {fmap.shape[2]} canaux"

        draw.text((left_margin, y_top - 24), l1, fill=(20, 20, 20), font=font)
        draw.text((left_margin, y_top - 13), l2, fill=(60, 60, 60), font=font)
        canvas.paste(orig_thumb, (left_margin, y_top))

        channel_scores = np.std(fmap, axis=(0, 1))
        top_channels = np.argsort(channel_scores)[::-1][:n_cols]

        for col_idx, ch_idx in enumerate(top_channels):
            x_left = left_margin + tile_size + orig_gap + col_idx * (tile_size + col_gap)
            ch_map = fmap[:, :, ch_idx]
            c_min, c_max = float(ch_map.min()), float(ch_map.max())
            if c_max - c_min > 1e-8:
                ch_norm = ((ch_map - c_min) / (c_max - c_min) * 255.0).astype(np.uint8)
            else:
                ch_norm = np.zeros_like(ch_map, dtype=np.uint8)

            rgb_tile = _apply_viridis(ch_norm)
            resample_mode = Image.Resampling.NEAREST if ch_map.shape[0] <= 28 else Image.Resampling.BILINEAR
            tile_pil = Image.fromarray(rgb_tile).resize((tile_size, tile_size), resample_mode)
            canvas.paste(tile_pil, (x_left, y_top))

            ch_label = f"canal {int(ch_idx)}"
            draw.text((x_left + tile_size // 2 - len(ch_label) * 3, y_top - 14), ch_label, fill=(30, 30, 30), font=font)

    weights = np.mean(grads[0], axis=(0, 1))
    cam = np.tensordot(conv_out[0], weights, axes=([2], [0]))
    cam = np.maximum(cam, 0)
    if cam.max() > 1e-8:
        cam = cam / cam.max()

    heatmap_rgb = _apply_jet_colormap(cam)

    # Grad-CAM brut (7x7) sans lissage
    gradcam_raw_pil = Image.fromarray(heatmap_rgb).resize(orig_image.size, Image.Resampling.NEAREST)

    # Grad-CAM lissé et superposé
    heatmap_pil = Image.fromarray(heatmap_rgb).resize(orig_image.size, Image.Resampling.BICUBIC)
    gradcam_overlay = Image.blend(orig_image.convert("RGB"), heatmap_pil, alpha=0.45)

    return _encode_pil_to_b64(canvas), _encode_pil_to_b64(gradcam_raw_pil), _encode_pil_to_b64(gradcam_overlay)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    explain_fn = _build_explainability_models(model)
    explain_fn(tf.zeros((1, 224, 224, 3), dtype=tf.float32))

    ml_models["resnet"] = model
    ml_models["explain_fn"] = explain_fn
    yield
    ml_models.clear()


app = FastAPI(title="API Détection de Casque (ResNet50)", lifespan=lifespan)


def prepare_image(image: Image.Image) -> tf.Tensor:
    image = image.resize((224, 224))
    img_array = tf.keras.utils.img_to_array(image)
    img_array = np.expand_dims(img_array, axis=0)
    return tf.convert_to_tensor(img_array, dtype=tf.float32)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Le fichier envoyé n'est pas une image.")

    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        input_tensor = prepare_image(image)

        start_time = time.perf_counter()
        preds_t, stage_fmaps_t, conv_out_t, grads_t = ml_models["explain_fn"](input_tensor)
        preds = preds_t.numpy()
        inference_time_ms = (time.perf_counter() - start_time) * 1000

        if preds.shape[-1] == 1:
            score_class_1 = float(preds[0][0])
            probs = {
                CLASSES[0]: round(1.0 - score_class_1, 4),
                CLASSES[1]: round(score_class_1, 4),
            }
        else:
            probs = {
                CLASSES[0]: round(float(preds[0][0]), 4),
                CLASSES[1]: round(float(preds[0][1]), 4),
            }

        predicted_class = max(probs, key=probs.get)
        confidence = probs[predicted_class]

        feature_maps_b64, gradcam_raw_b64, gradcam_b64 = generate_visualizations(
            image,
            file.filename or "image.jpg",
            predicted_class,
            confidence,
            [t.numpy() for t in stage_fmaps_t],
            conv_out_t.numpy(),
            grads_t.numpy(),
        )

        return {
            "prediction": predicted_class,
            "has_helmet": predicted_class == "With Helmet",
            "confidence": confidence,
            "probabilities": probs,
            "inference_time_ms": round(inference_time_ms, 1),
            "feature_maps_b64": feature_maps_b64,
            "gradcam_raw_b64": gradcam_raw_b64,
            "gradcam_b64": gradcam_b64,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de l'inférence : {str(e)}")
