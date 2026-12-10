"""
EmotionLens API: recibe un cuadro de la webcam, detecta el rostro con MTCNN
y predice la emoción con la CNN entrenada en FER2013.

Contrato con el front (apps/web/src/services/api.js):
    POST /analyze   multipart/form-data, campo "frame" (JPEG)
    →  {"face_detected": true, "scores": {"alegria": 0.71, "tristeza": 0.05, ...}}
    →  {"face_detected": false, "scores": {}}
Los ids de "scores" son los mismos de apps/web/src/data/emotions.js.
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from mtcnn import MTCNN
from tensorflow import keras

# ---------------------------- Configuración ----------------------------
BASE = Path(__file__).resolve().parent.parent          # apps/api
RUTA_MODELO = BASE / "modelo" / "modelo_emociones.keras"
RUTA_CLASES = BASE / "modelo" / "emociones.json"

TAM = 48                 # tamaño con el que se entrenó la CNN
MARGEN = 0.10            # margen extra alrededor del recuadro de MTCNN
CONF_MIN_ROSTRO = 0.90   # confianza mínima de MTCNN para aceptar un rostro
ANCHO_MAX = 640          # si llega una imagen más grande, se reduce

# Clase del modelo (emociones.json)  →  id del front (data/emotions.js)
# "aburrimiento" y "verguenza" no las predice el modelo: el front las deja en 0%.
MAPEO_FRONT = {
    "Enojo": "furia",
    "Disgusto": "desagrado",
    "Felicidad": "alegria",
    "Miedo": "temor",
    "Neutral": "ansiedad",
    "Sorpresa": "sorpresa",
    "Tristeza": "tristeza",
}

# ------------------------- Carga (una sola vez) -------------------------
modelo = keras.models.load_model(RUTA_MODELO)
EMOCIONES = json.loads(RUTA_CLASES.read_text(encoding="utf-8"))
faltantes = [e for e in EMOCIONES if e not in MAPEO_FRONT]
if faltantes:
    raise RuntimeError(f"Emociones sin id del front en MAPEO_FRONT: {faltantes}")

detector = MTCNN()

# Calentamiento: la primera predicción de TensorFlow es lenta
modelo(np.zeros((1, TAM, TAM, 1), dtype="float32"), training=False)

origenes = [o.strip() for o in
            os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",") if o.strip()]

app = FastAPI(title="EmotionLens API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=origenes,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def leer_imagen(datos: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="No se pudo leer la imagen")
    if img.shape[1] > ANCHO_MAX:
        escala = ANCHO_MAX / img.shape[1]
        img = cv2.resize(img, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    return img


def recortar_rostro(img: np.ndarray):
    """Regresa el rostro más grande en gris de 48x48, o None si no hay rostro."""
    alto, ancho = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    caras = [c for c in detector.detect_faces(rgb) if c["confidence"] >= CONF_MIN_ROSTRO]
    if not caras:
        return None

    cara = max(caras, key=lambda c: c["box"][2] * c["box"][3])
    x, y, w, h = (int(v) for v in cara["box"])
    m = int(MARGEN * max(w, h))
    x1, y1 = max(x - m, 0), max(y - m, 0)
    x2, y2 = min(x + w + m, ancho), min(y + h + m, alto)
    if x2 <= x1 or y2 <= y1:
        return None

    # MISMO preprocesamiento que en el entrenamiento: gris, 48x48, valores 0-255
    gris = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    return cv2.resize(gris, (TAM, TAM), interpolation=cv2.INTER_AREA)


@app.get("/")
@app.get("/health")
def health():
    return {"estado": "ok", "emociones": [MAPEO_FRONT[e] for e in EMOCIONES]}


@app.post("/analyze")
def analyze(frame: UploadFile = File(...)):
    img = leer_imagen(frame.file.read())
    rostro = recortar_rostro(img)
    if rostro is None:
        return {"face_detected": False, "scores": {}}

    entrada = rostro.reshape(1, TAM, TAM, 1).astype("float32")
    probs = modelo(entrada, training=False).numpy()[0]

    # El front convierte estos puntajes en porcentajes enteros que suman 100
    scores = {MAPEO_FRONT[e]: round(float(p), 4) for e, p in zip(EMOCIONES, probs)}
    return {"face_detected": True, "scores": scores}
