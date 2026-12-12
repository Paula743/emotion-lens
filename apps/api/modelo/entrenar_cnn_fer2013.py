"""
Entrenamiento de la CNN de clasificación de emociones faciales con FER2013.

Este script entrena el modelo utilizado por EmotionLens (ejecutado originalmente
en Google Colab con GPU) sobre el conjunto de datos FER2013 (~35,000 rostros en
escala de grises de 48x48 píxeles distribuidos en 7 clases).

Estructura esperada del dataset (Kaggle "msambare/fer2013"):
    fer2013/
        train/  angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/
        test/   angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/

Artefactos generados (consumidos por apps/api/app/main.py y reconocimiento_cnn.py):
    modelo_emociones.keras   Modelo entrenado con preprocesamiento integrado.
    emociones.json           Lista ordenada de clases correspondiente al vector de salida.
    curvas_entrenamiento.png Gráficas de exactitud y pérdida en entrenamiento/validación.
    matriz_confusion.png     Matriz de confusión normalizada sobre el conjunto de prueba.
"""
import os
import json
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# Parámetros de entrada y entrenamiento
DATASET = 'fer2013'          # Carpeta raíz con subdirectorios train/ y test/
TAM = 48                     # Resolución estándar de FER2013 (48x48)
EPOCAS = 60                  # Límite superior; EarlyStopping detiene antes si no mejora
LOTE = 64
SEMILLA = 42

# Mapeo de carpetas de FER2013 al nombre de clase guardado en emociones.json.
# El orden define los índices de salida de la CNN y debe coincidir con MAPEO_FRONT
# en apps/api/app/main.py.
CLASES = {
    'angry':    'Enojo',
    'disgust':  'Disgusto',
    'happy':    'Felicidad',
    'fear':     'Miedo',
    'neutral':  'Neutral',
    'surprise': 'Sorpresa',
    'sad':      'Tristeza',
}

# "disgust" tiene muy pocas muestras (~436 frente a ~7,000 de "happy").
# Las clases minoritarias se sobremuestrean al azar hasta este mínimo; el aumento
# de datos integrado en la red varía cada copia en cada época.
MIN_POR_CLASE = 2000

# Ruta opcional a un dataset propio con subcarpetas por emoción (mismos nombres
# que CLASES.values()) para complementar FER2013, o None para usar solo FER2013.
DATA_PROPIA = None

NOMBRES = list(CLASES.values())


def cargar_carpeta(ruta_base, mapa):
    """Carga imágenes de subcarpetas en escala de grises de 48x48 píxeles.

    Args:
        ruta_base: Ruta a la partición del dataset (por ejemplo, fer2013/train).
        mapa: Diccionario {nombre_subcarpeta: nombre_clase}.

    Returns:
        Tupla (X, y) con imágenes uint8 de forma (N, 48, 48, 1) en rango 0-255
        y sus etiquetas enteras correspondientes.
    """
    X, y = [], []
    for carpeta, nombre in mapa.items():
        ruta = os.path.join(ruta_base, carpeta)
        if not os.path.isdir(ruta):
            print('  (no existe, se omite):', ruta)
            continue
        etiqueta = NOMBRES.index(nombre)
        archivos = os.listdir(ruta)
        for archivo in archivos:
            img = cv2.imread(os.path.join(ruta, archivo), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if img.shape != (TAM, TAM):
                img = cv2.resize(img, (TAM, TAM), interpolation=cv2.INTER_AREA)
            X.append(img)
            y.append(etiqueta)
        print('  {:<10} {:>6} imágenes'.format(nombre, len(archivos)))
    X = np.array(X, dtype=np.uint8).reshape(-1, TAM, TAM, 1)
    y = np.array(y, dtype=np.int64)
    return X, y


def construir_modelo(num_clases):
    """Construye y compila la CNN para clasificación de expresiones faciales.

    Incluye normalización y aumento de datos dentro del grafo del modelo para
    que los scripts de inferencia (main.py y reconocimiento_cnn.py) puedan
    enviar directamente tensores en rango 0-255 sin preprocesamiento adicional.
    """
    # Capas de aumento activas únicamente durante entrenamiento (training=True)
    aumento = keras.Sequential([
        layers.RandomFlip('horizontal'),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomContrast(0.2),
    ], name='aumento_datos')

    def bloque(x, filtros):
        # use_bias=False porque BatchNormalization aporta su propio parámetro de desplazamiento
        x = layers.Conv2D(filtros, 3, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(filtros, 3, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D()(x)
        return layers.Dropout(0.25)(x)

    entradas = keras.Input(shape=(TAM, TAM, 1))
    x = layers.Rescaling(1.0 / 255)(entradas)
    x = aumento(x)
    x = bloque(x, 32)    # 48x48 -> 24x24
    x = bloque(x, 64)    # 24x24 -> 12x12
    x = bloque(x, 128)   # 12x12 -> 6x6
    x = bloque(x, 256)   # 6x6   -> 3x3
    x = layers.Flatten()(x)
    x = layers.Dense(256, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.5)(x)
    salidas = layers.Dense(num_clases, activation='softmax')(x)

    modelo = keras.Model(entradas, salidas, name='cnn_emociones')
    modelo.compile(optimizer=keras.optimizers.Adam(1e-3),
                   loss='sparse_categorical_crossentropy',
                   metrics=['accuracy'])
    return modelo


def graficar_curvas(hist):
    """Guarda las gráficas de exactitud y pérdida de entrenamiento y validación."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist.history['accuracy'], label='entrenamiento')
    ax[0].plot(hist.history['val_accuracy'], label='validación')
    ax[0].set_title('Exactitud'); ax[0].set_xlabel('época'); ax[0].legend()
    ax[1].plot(hist.history['loss'], label='entrenamiento')
    ax[1].plot(hist.history['val_loss'], label='validación')
    ax[1].set_title('Pérdida'); ax[1].set_xlabel('época'); ax[1].legend()
    fig.tight_layout()
    fig.savefig('curvas_entrenamiento.png', dpi=120)


def matriz_confusion(y_real, y_pred, n):
    """Calcula la matriz de confusión de n x n a partir de etiquetas reales y predichas."""
    m = np.zeros((n, n), dtype=int)
    for r, p in zip(y_real, y_pred):
        m[r, p] += 1
    return m


def graficar_matriz(m):
    """Genera y guarda la matriz de confusión normalizada por fila (clase real)."""
    fig, ax = plt.subplots(figsize=(7, 6))
    norm = m / m.sum(axis=1, keepdims=True)
    ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(NOMBRES))); ax.set_xticklabels(NOMBRES, rotation=45, ha='right')
    ax.set_yticks(range(len(NOMBRES))); ax.set_yticklabels(NOMBRES)
    ax.set_xlabel('Predicción'); ax.set_ylabel('Real')
    for i in range(len(NOMBRES)):
        for j in range(len(NOMBRES)):
            ax.text(j, i, '{:.0%}'.format(norm[i, j]), ha='center', va='center',
                    color='white' if norm[i, j] > 0.5 else 'black', fontsize=9)
    ax.set_title('Matriz de confusión (prueba)')
    fig.tight_layout()
    fig.savefig('matriz_confusion.png', dpi=120)


if __name__ == '__main__':
    tf.random.set_seed(SEMILLA)
    rng = np.random.default_rng(SEMILLA)

    # Carga de particiones de entrenamiento y prueba
    print('Cargando entrenamiento...')
    X_train, y_train = cargar_carpeta(os.path.join(DATASET, 'train'), CLASES)
    if DATA_PROPIA:
        print('Cargando tus fotos...')
        Xp, yp = cargar_carpeta(DATA_PROPIA, {n: n for n in NOMBRES})
        X_train = np.concatenate([X_train, Xp]); y_train = np.concatenate([y_train, yp])
    print('Cargando prueba...')
    X_test, y_test = cargar_carpeta(os.path.join(DATASET, 'test'), CLASES)

    # Separa 10% del conjunto de entrenamiento para validación antes de sobremuestrear,
    # evitando filtrar copias duplicadas hacia validación
    idx = rng.permutation(len(X_train))
    corte = int(len(idx) * 0.9)
    X_val, y_val = X_train[idx[corte:]], y_train[idx[corte:]]
    X_train, y_train = X_train[idx[:corte]], y_train[idx[:corte]]
    print('Entrenamiento: {}  Validación: {}  Prueba: {}'.format(len(X_train), len(X_val), len(X_test)))

    # Sobremuestreo de clases minoritarias únicamente en entrenamiento
    extra = []
    for i, n in enumerate(NOMBRES):
        idx_clase = np.where(y_train == i)[0]
        if 0 < len(idx_clase) < MIN_POR_CLASE:
            elegidos = rng.choice(idx_clase, MIN_POR_CLASE - len(idx_clase), replace=True)
            extra.append(elegidos)
            print('  Sobremuestreo {}: {} -> {}'.format(n, len(idx_clase), MIN_POR_CLASE))
    if extra:
        extra = np.concatenate(extra)
        X_train = np.concatenate([X_train, X_train[extra]])
        y_train = np.concatenate([y_train, y_train[extra]])
        mezcla = rng.permutation(len(X_train))
        X_train, y_train = X_train[mezcla], y_train[mezcla]

    # Ponderación inversa a la frecuencia para compensar el desbalance restante en FER2013
    conteo = np.bincount(y_train, minlength=len(NOMBRES))
    pesos = {i: len(y_train) / (len(NOMBRES) * c) for i, c in enumerate(conteo)}
    print('Pesos por clase:', {NOMBRES[i]: round(p, 2) for i, p in pesos.items()})

    modelo = construir_modelo(len(NOMBRES))
    modelo.summary()

    # Guarda el mejor punto de control y ajusta la tasa de aprendizaje ante estancamiento
    callbacks = [
        keras.callbacks.ModelCheckpoint('modelo_emociones.keras', monitor='val_accuracy',
                                        save_best_only=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, verbose=1),
        keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=10,
                                      restore_best_weights=True, verbose=1),
    ]

    hist = modelo.fit(X_train, y_train,
                      validation_data=(X_val, y_val),
                      epochs=EPOCAS, batch_size=LOTE,
                      class_weight=pesos, callbacks=callbacks)

    graficar_curvas(hist)

    # Evaluación final sobre el conjunto de prueba (imágenes no vistas en entrenamiento ni validación)
    perdida, exactitud = modelo.evaluate(X_test, y_test, verbose=0)
    print('\nExactitud en prueba: {:.2%}'.format(exactitud))

    y_pred = np.argmax(modelo.predict(X_test, verbose=0), axis=1)
    m = matriz_confusion(y_test, y_pred, len(NOMBRES))
    print('\nExactitud por emoción:')
    for i, n in enumerate(NOMBRES):
        print('  {:<10} {:.2%}'.format(n, m[i, i] / max(m[i].sum(), 1)))
    graficar_matriz(m)

    # Exporta los artefactos consumidos por apps/api/app/main.py y reconocimiento_cnn.py
    modelo.save('modelo_emociones.keras')
    with open('emociones.json', 'w', encoding='utf-8') as f:
        json.dump(NOMBRES, f, ensure_ascii=False)
    print('\nListo: modelo_emociones.keras, emociones.json, curvas_entrenamiento.png, matriz_confusion.png')
