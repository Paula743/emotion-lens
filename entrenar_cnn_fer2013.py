"""
Entrena una CNN para reconocer emociones de CUALQUIER persona usando FER2013.

FER2013: ~35,000 rostros de miles de personas distintas, en gris de 48x48.
Descárgalo de Kaggle (dataset "msambare/fer2013"). Al descomprimir queda así:

    fer2013/
        train/  angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/
        test/   angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/

Uso:
    pip install tensorflow opencv-python numpy matplotlib
    python entrenar_cnn_fer2013.py

Genera:
    modelo_emociones.keras   -> el modelo entrenado
    emociones.json           -> el orden de las clases (lo lee el script de la webcam)
    curvas_entrenamiento.png -> gráficas de exactitud y pérdida
    matriz_confusion.png     -> matriz de confusión en el conjunto de prueba

Consejo: en CPU cada época tarda unos minutos; en Google Colab con GPU tarda segundos.
"""
import os
import json
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# ------------------------------ Configuración ------------------------------
DATASET = 'fer2013'          # carpeta con train/ y test/
TAM = 48                     # tamaño de las imágenes de FER2013
EPOCAS = 60                  # EarlyStopping se detiene antes si ya no mejora
LOTE = 64
SEMILLA = 42

# Carpeta de FER2013 -> nombre de tu emoción (las 7 emociones de FER2013).
CLASES = {
    'angry':    'Enojo',
    'disgust':  'Disgusto',
    'happy':    'Felicidad',
    'fear':     'Miedo',
    'neutral':  'Neutral',
    'surprise': 'Sorpresa',
    'sad':      'Tristeza',
}

# "disgust" tiene muy pocas imágenes (~436 contra ~7,000 de "happy").
# Las clases con menos de este número se repiten al azar hasta alcanzarlo; como el
# aumento de datos está dentro del modelo, cada copia se ve distinta en cada época.
MIN_POR_CLASE = 2000

# (Opcional) también puedes sumar tus fotos capturadas con captura.py.
# Pon la ruta a tu carpeta data (subcarpetas Enojo, Felicidad, ...) o déjalo en None.
DATA_PROPIA = None   # ej. 'C:/Users/maria/Downloads/Emociones/Emociones/data'

NOMBRES = list(CLASES.values())


def cargar_carpeta(ruta_base, mapa):
    """Lee las imágenes de cada subcarpeta en gris, las pasa a 48x48 y regresa X, y."""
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
    aumento = keras.Sequential([
        layers.RandomFlip('horizontal'),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomContrast(0.2),
    ], name='aumento_datos')

    def bloque(x, filtros):
        x = layers.Conv2D(filtros, 3, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(filtros, 3, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D()(x)
        return layers.Dropout(0.25)(x)

    entradas = keras.Input(shape=(TAM, TAM, 1))
    x = layers.Rescaling(1.0 / 255)(entradas)   # normalización dentro del modelo
    x = aumento(x)                               # solo actúa al entrenar
    x = bloque(x, 32)    # 48 -> 24
    x = bloque(x, 64)    # 24 -> 12
    x = bloque(x, 128)   # 12 -> 6
    x = bloque(x, 256)   # 6  -> 3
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
    m = np.zeros((n, n), dtype=int)
    for r, p in zip(y_real, y_pred):
        m[r, p] += 1
    return m


def graficar_matriz(m):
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

    print('Cargando entrenamiento...')
    X_train, y_train = cargar_carpeta(os.path.join(DATASET, 'train'), CLASES)
    if DATA_PROPIA:
        print('Cargando tus fotos...')
        Xp, yp = cargar_carpeta(DATA_PROPIA, {n: n for n in NOMBRES})
        X_train = np.concatenate([X_train, Xp]); y_train = np.concatenate([y_train, yp])
    print('Cargando prueba...')
    X_test, y_test = cargar_carpeta(os.path.join(DATASET, 'test'), CLASES)

    # Separar 10% del entrenamiento para validación
    idx = rng.permutation(len(X_train))
    corte = int(len(idx) * 0.9)
    X_val, y_val = X_train[idx[corte:]], y_train[idx[corte:]]
    X_train, y_train = X_train[idx[:corte]], y_train[idx[:corte]]
    print('Entrenamiento: {}  Validación: {}  Prueba: {}'.format(len(X_train), len(X_val), len(X_test)))

    # Sobremuestreo de clases chicas (solo en entrenamiento; validación y prueba quedan reales)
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

    # Pesos por clase: FER2013 tiene muchas más caras felices que de miedo
    conteo = np.bincount(y_train, minlength=len(NOMBRES))
    pesos = {i: len(y_train) / (len(NOMBRES) * c) for i, c in enumerate(conteo)}
    print('Pesos por clase:', {NOMBRES[i]: round(p, 2) for i, p in pesos.items()})

    modelo = construir_modelo(len(NOMBRES))
    modelo.summary()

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

    # Evaluación final con imágenes que el modelo nunca vio
    perdida, exactitud = modelo.evaluate(X_test, y_test, verbose=0)
    print('\nExactitud en prueba: {:.2%}'.format(exactitud))

    y_pred = np.argmax(modelo.predict(X_test, verbose=0), axis=1)
    m = matriz_confusion(y_test, y_pred, len(NOMBRES))
    print('\nExactitud por emoción:')
    for i, n in enumerate(NOMBRES):
        print('  {:<10} {:.2%}'.format(n, m[i, i] / max(m[i].sum(), 1)))
    graficar_matriz(m)

    modelo.save('modelo_emociones.keras')
    with open('emociones.json', 'w', encoding='utf-8') as f:
        json.dump(NOMBRES, f, ensure_ascii=False)
    print('\nListo: modelo_emociones.keras, emociones.json, curvas_entrenamiento.png, matriz_confusion.png')
