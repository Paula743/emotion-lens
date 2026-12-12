"""
Prototipo local de reconocimiento de emociones en tiempo real con OpenCV.

Utiliza la CNN entrenada por entrenar_cnn_fer2013.py (modelo_emociones.keras y
emociones.json) para clasificar expresiones faciales desde la cámara web en una
ventana de escritorio. En el servicio de producción (apps/api/app/main.py), este
flujo se reemplaza por FastAPI y detección facial con MTCNN.

Archivos esperados en el directorio de ejecución:
    modelo_emociones.keras   Modelo entrenado con FER2013.
    emociones.json           Lista ordenada de etiquetas de salida.
    Emojis/                  Imágenes opcionales por emoción (felicidad.jpeg, etc.).
"""
import json
from collections import deque
import cv2
import numpy as np
from tensorflow import keras

# Parámetros de preprocesamiento, umbral de confianza y visualización
TAM = 48               # Resolución de entrada (48x48) esperada por la CNN de FER2013
UMBRAL = 0.45          # Debajo de este valor la predicción se etiqueta como "Dudoso"
SUAVIZADO = 8          # Ventana de cuadros recientes promediados para estabilizar la salida

# Carga única del modelo y del catálogo de clases generados por entrenar_cnn_fer2013.py
modelo = keras.models.load_model('modelo_emociones.keras')
with open('emociones.json', encoding='utf-8') as f:
    EMOCIONES = json.load(f)

# Imágenes opcionales mostradas en el panel lateral según la emoción predominante
EMOJIS = {
    'Felicidad': 'Emojis/felicidad.jpeg',
    'Enojo': 'Emojis/enojo.jpeg',
    'Sorpresa': 'Emojis/sorpresa.jpeg',
    'Tristeza': 'Emojis/tristeza.jpeg',
    'Neutral': 'Emojis/neutral.jpeg',
    'Miedo': 'Emojis/miedo.jpeg',
    'Disgusto': 'Emojis/disgusto.jpeg',
}


def emotionImage(emotion, alto):
    """Carga la imagen asociada a una emoción y la ajusta al alto del cuadro.

    Si no existe el archivo en Emojis/, devuelve un panel negro con el nombre
    de la emoción para mantener las dimensiones exigidas por cv2.hconcat.
    """
    ruta = EMOJIS.get(emotion)
    image = cv2.imread(ruta) if ruta else None
    if image is None:
        image = np.zeros((alto, 300, 3), dtype=np.uint8)
        cv2.putText(image, emotion, (20, alto // 2), 2, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
        return image
    return cv2.resize(image, (300, alto))


def dibujar_barras(panel, probs):
    """Dibuja las barras de probabilidad de las 7 emociones en la base del panel."""
    alto = panel.shape[0]
    y0 = alto - 25 * len(EMOCIONES) - 10
    cv2.rectangle(panel, (0, y0 - 10), (300, alto), (0, 0, 0), -1)
    for i, (nombre, p) in enumerate(zip(EMOCIONES, probs)):
        y = y0 + i * 25
        cv2.putText(panel, nombre, (8, y + 15), 1, 1.1, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(panel, (110, y + 3), (110 + int(170 * p), y + 18), (0, 200, 0), -1)
    return panel


# Detector Haar Cascade para pruebas locales rápidas (la API web usa MTCNN)
faceClassif = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
historial = deque(maxlen=SUAVIZADO)

# CAP_DSHOW agiliza la apertura en Windows; en macOS o Linux usar cv2.VideoCapture(0)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    alto = frame.shape[0]
    panel = np.zeros((alto, 300, 3), dtype=np.uint8)

    faces = faceClassif.detectMultiScale(gray, 1.3, 5)
    if len(faces) == 0:
        # Reinicia el promedio temporal para no arrastrar emociones previas sin rostro
        historial.clear()

    # Evalúa únicamente el rostro de mayor área (sujeto principal frente a la cámara)
    for (x, y, w, h) in sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[:1]:
        # Replica el preprocesamiento del entrenamiento: gris, 48x48 y valores 0-255
        rostro = gray[y:y + h, x:x + w]
        rostro = cv2.resize(rostro, (TAM, TAM), interpolation=cv2.INTER_AREA)
        entrada = rostro.reshape(1, TAM, TAM, 1).astype('float32')

        # training=False ejecuta en modo inferencia (la capa Rescaling normaliza internamente)
        probs = modelo(entrada, training=False).numpy()[0]
        historial.append(probs)
        probs = np.mean(historial, axis=0)

        idx = int(np.argmax(probs))
        emocion, confianza = EMOCIONES[idx], probs[idx]

        if confianza >= UMBRAL:
            color = (0, 255, 0)
            texto = '{} {:.0f}%'.format(emocion, confianza * 100)
            panel = emotionImage(emocion, alto)
        else:
            color = (0, 255, 255)
            texto = 'Dudoso ({})'.format(emocion)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, texto, (x, y - 10), 2, 0.9, color, 1, cv2.LINE_AA)
        panel = dibujar_barras(panel, probs)

    cv2.imshow('nFrame', cv2.hconcat([frame, panel]))
    # Tecla Esc (código 27) para cerrar la ventana
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
