import io

import numpy as np
from deepface import DeepFace
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "https://TU-SITIO.netlify.app"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Emoción de DeepFace -> id que usa el front
MAPA = {
    "angry": "furia",
    "disgust": "desagrado",
    "happy": "alegria",
    "sad": "tristeza",
    "fear": "temor",
    "surprise": "sorpresa",
    "neutral": "neutral",
}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
def analyze(frame: UploadFile = File(...)):
    contenido = frame.file.read()
    imagen = Image.open(io.BytesIO(contenido)).convert("RGB")
    cuadro = np.array(imagen)[:, :, ::-1]  # RGB -> BGR, el formato que espera DeepFace

    try:
        resultado = DeepFace.analyze(cuadro, actions=["emotion"], enforce_detection=True)
    except ValueError:
        return {"face_detected": False, "scores": {}}

    r = resultado[0] if isinstance(resultado, list) else resultado
    scores = {MAPA[k]: float(v) / 100 for k, v in r["emotion"].items() if k in MAPA}
    return {"face_detected": True, "scores": scores}