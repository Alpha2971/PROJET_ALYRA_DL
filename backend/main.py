import io
import os
import time
from contextlib import asynccontextmanager

# Réduit les logs verbeux de TensorFlow au démarrage
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

ml_models = {}

# Nom du modèle utilisé 
MODEL_PATH = "resnet50_helmet_classifier.keras"

# Classes du train (0 = Avec casque, 1 = Sans casque)
CLASSES = ["With Helmet", "Without Helmet"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Chargement unique du modèle en mémoire au démarrage de l'API
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    ml_models["resnet"] = model
    yield
    ml_models.clear()


app = FastAPI(title="API Détection de Casque (ResNet50)", lifespan=lifespan)


def prepare_image(image: Image.Image) -> np.ndarray:
    image = image.resize((224, 224))
    img_array = tf.keras.utils.img_to_array(image)  # Shape: (224, 224, 3), valeurs [0, 255]
    img_array = np.expand_dims(img_array, axis=0)   # Shape: (1, 224, 224, 3)
    # Le prétraitement preprocess_input est déjà intégré dans le modèle Keras.
    return img_array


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

        # Mesure du temps d'inférence pur du modèle
        start_time = time.perf_counter()
        preds = ml_models["resnet"].predict(input_tensor, verbose=0)
        inference_time_ms = (time.perf_counter() - start_time) * 1000

        # Calcul des probabilités par classe 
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

        return {
            "prediction": predicted_class,
            "has_helmet": predicted_class == "With Helmet",
            "confidence": confidence,
            "probabilities": probs,
            "inference_time_ms": round(inference_time_ms, 1),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de l'inférence : {str(e)}")