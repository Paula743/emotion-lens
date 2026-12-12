"""
EmotionLens API: servicio de inferencia para reconocimiento de emociones faciales.

Recibe cuadros capturados desde la cámara web, detecta el rostro principal mediante
MTCNN y clasifica la emoción usando una red neuronal convolucional (CNN) entrenada
con el conjunto de datos FER2013.

Contrato con el cliente web (apps/web/src/services/api.js):
    POST /analyze (multipart/form-data, campo "frame" en formato JPEG)
    - Con rostro: {"face_detected": true, "scores": {"alegria": 0.71, ...}}
    - Sin rostro: {"face_detected": false, "scores": {}}

Los identificadores en "scores" corresponden a los definidos en
apps/web/src/data/emotions.js.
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

# Rutas del modelo entrenado y del catálogo de clases
BASE = Path(__file__).resolve().parent.parent  # Directorio raíz del servicio (apps/api)
RUTA_MODELO = BASE / "modelo" / "modelo_emociones.keras"
RUTA_CLASES = BASE / "modelo" / "emociones.json"

# Parámetros de preprocesamiento y detección
TAM = 48                # Resolución de entrada (48x48) requerida por la CNN de FER2013
MARGEN = 0.10           # Margen proporcional agregado al recuadro de MTCNN para no recortar rasgos
CONF_MIN_ROSTRO = 0.90  # Umbral mínimo de confianza de MTCNN para descartar falsos positivos
ANCHO_MAX = 640         # Ancho máximo antes de redimensionar, para reducir latencia en MTCNN

# Traducción de clases del modelo (emociones.json) a los identificadores del frontend.
# Las clases "aburrimiento" y "verguenza" no existen en FER2013; el frontend las mantiene en 0%.
MAPEO_FRONT = {
    "Enojo": "furia",
    "Disgusto": "desagrado",
    "Felicidad": "alegria",
    "Miedo": "temor",
    "Neutral": "ansiedad",
    "Sorpresa": "sorpresa",
    "Tristeza": "tristeza",
}

# Carga única al iniciar el servidor para evitar lectura de disco en cada petición
modelo = keras.models.load_model(RUTA_MODELO)
EMOCIONES = json.loads(RUTA_CLASES.read_text(encoding="utf-8"))

# Validación temprana: garantiza que todas las salidas del modelo tengan correspondencia en el frontend
faltantes = [e for e in EMOCIONES if e not in MAPEO_FRONT]
if faltantes:
    raise RuntimeError(f"Emociones sin id del front en MAPEO_FRONT: {faltantes}")

detector = MTCNN()

# Inferencia de calentamiento con un tensor vacío para inicializar el grafo de TensorFlow
# y evitar latencia elevada en la primera petición real
modelo(np.zeros((1, TAM, TAM, 1), dtype="float32"), training=False)

# Configuración de FastAPI y política CORS a partir de variables de entorno
origenes = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",")
    if o.strip()
]

app = FastAPI(title="EmotionLens API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=origenes,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def leer_imagen(datos: bytes) -> np.ndarray:
    """Decodifica un arreglo de bytes en una imagen BGR de OpenCV.

    Si el ancho supera ANCHO_MAX, reduce proporcionalmente la imagen para
    optimizar el tiempo de ejecución del detector facial.

    Args:
        datos: Contenido binario de la imagen recibida.

    Returns:
        Matriz NumPy de la imagen en formato BGR.

    Raises:
        HTTPException: Error 400 si los bytes no corresponden a una imagen válida.
    """
    img = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="No se pudo leer la imagen")

    if img.shape[1] > ANCHO_MAX:
        escala = ANCHO_MAX / img.shape[1]
        # INTER_AREA evita aliasing al reducir la resolución
        img = cv2.resize(img, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)

    return img


def recortar_rostro(img: np.ndarray):
    """Detecta el rostro más prominente y lo preprocesa para la CNN.

    Aplica detección con MTCNN, selecciona el rostro de mayor área asumiendo
    que corresponde al sujeto principal y lo transforma al formato de entrada
    esperado por el modelo (escala de grises, 48x48, rango 0-255).

    Args:
        img: Imagen completa en formato BGR.

    Returns:
        Matriz NumPy de 48x48 en escala de grises, o None si no se detecta
        ningún rostro válido.
    """
    alto, ancho = img.shape[:2]

    # MTCNN opera sobre RGB, mientras OpenCV decodifica en BGR
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    caras = [c for c in detector.detect_faces(rgb) if c["confidence"] >= CONF_MIN_ROSTRO]
    if not caras:
        return None

    # Selecciona el rostro con mayor área de caja delimitadora (w * h)
    cara = max(caras, key=lambda c: c["box"][2] * c["box"][3])
    x, y, w, h = (int(v) for v in cara["box"])

    # Aplica el margen adicional limitando las coordenadas a los bordes de la imagen
    m = int(MARGEN * max(w, h))
    x1, y1 = max(x - m, 0), max(y - m, 0)
    x2, y2 = min(x + w + m, ancho), min(y + h + m, alto)
    if x2 <= x1 or y2 <= y1:
        return None

    # Replica el preprocesamiento del entrenamiento: escala de grises, 48x48 y valores 0-255
    gris = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    return cv2.resize(gris, (TAM, TAM), interpolation=cv2.INTER_AREA)


@app.get("/")
@app.get("/health")
def health():
    """Endpoint de verificación de estado del servicio y clases soportadas."""
    return {"estado": "ok", "emociones": [MAPEO_FRONT[e] for e in EMOCIONES]}


@app.post("/analyze")
def analyze(frame: UploadFile = File(...)):
    """Analiza un cuadro de imagen y devuelve las probabilidades por emoción.

    Args:
        frame: Archivo de imagen enviado como multipart/form-data.

    Returns:
        Diccionario con el indicador booleano de detección facial y el mapa
        de probabilidades redondeadas a cuatro decimales por cada emoción.
    """
    img = leer_imagen(frame.file.read())
    rostro = recortar_rostro(img)
    if rostro is None:
        return {"face_detected": False, "scores": {}}

    # Ajusta las dimensiones al formato de tensor (batch, alto, ancho, canales)
    entrada = rostro.reshape(1, TAM, TAM, 1).astype("float32")

    # Invocación directa en modo inferencia (desactiva capas exclusivas de entrenamiento
    # y evita la sobrecarga de model.predict para lotes de una sola imagen)
    probs = modelo(entrada, training=False).numpy()[0]

    # El cliente web normaliza estos puntajes a porcentajes enteros que suman 100
    scores = {MAPEO_FRONT[e]: round(float(p), 4) for e, p in zip(EMOCIONES, probs)}
    return {"face_detected": True, "scores": scores}
