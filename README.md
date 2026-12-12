# EmotionLens

Sistema web de reconocimiento de emociones faciales en tiempo real basado en visión por computadora y aprendizaje profundo. Captura cuadros de video desde la cámara web del usuario, detecta el rostro principal y estima la distribución porcentual de siete expresiones faciales.

---

## Integrantes del proyecto

- Ximena Abyade Campos Miranda
- Alberto Mosqueda Lazaro
- Maria Paula Flores Prieto
- Juan Pablo Hernández Martínez

---

## Arquitectura del sistema

El proyecto está dividido en una aplicación cliente y un servicio de inferencia desacoplados, junto con los scripts utilizados para entrenar y validar el modelo:

```text
emotion-lens/
├── apps/
│   ├── api/                             # Servicio REST de inferencia (FastAPI + TensorFlow)
│   │   ├── app/main.py                  # Endpoints (/health, /analyze), detección MTCNN y predicción
│   │   ├── modelo/
│   │   │   ├── modelo_emociones.keras   # Modelo CNN entrenado con FER2013
│   │   │   ├── emociones.json           # Orden de clases del vector de salida
│   │   │   ├── entrenar_cnn_fer2013.py  # Entrenamiento de la CNN con FER2013 (Google Colab GPU)
│   │   │   └── reconocimiento_cnn.py    # Script de prueba en tiempo real en escritorio (OpenCV)
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   └── web/                             # Cliente web (Vue 3 + Vite)
│       ├── src/
│       │   ├── composables/             # Acceso a cámara (WebRTC) y ciclo de detección
│       │   ├── data/                    # Catálogo e identificadores de emociones del frontend
│       │   ├── services/api.js          # Comunicación con POST /analyze y modo simulado
│       │   ├── utils/percentages.js
│       │   ├── views/                   # HomeView y DetectorView
│       │   └── components/              # EmotionBar y MessageBox
│       ├── .env.example
│       └── package.json
└── netlify.toml                         # Configuración de despliegue del frontend en Netlify
```

### Flujo de funcionamiento

1. El usuario ingresa su nombre en la pantalla de bienvenida (`HomeView`) y otorga consentimiento para el uso de la cámara web.
2. El navegador captura cuadros desde el elemento `<video>` mediante `getUserMedia` y un `<canvas>` oculto, codificándolos en formato JPEG cada vez que concluye la petición anterior más una pausa de 1 segundo (`useDetector.js`).
3. El cliente envía la imagen a `POST /analyze` (`multipart/form-data`, campo `frame`).
4. La API decodifica la imagen, limita el ancho máximo a 640 px, detecta los rostros con **MTCNN** y selecciona el rostro de mayor área con confianza mínima de `0.90`.
5. El recorte facial (con un margen adicional del 10%) se convierte a escala de grises de `48x48` píxeles y se pasa por la **CNN** (`modelo_emociones.keras`).
6. La API devuelve `face_detected` y los puntajes de probabilidad por emoción; el frontend normaliza dichos puntajes a porcentajes enteros que suman 100 mediante el método del residuo mayor.

---

## Modelos y redes neuronales utilizadas

El sistema combina dos arquitecturas neuronales complementarias:

### 1. Detección facial: MTCNN
En el servicio de producción (`apps/api/app/main.py`) se utiliza **MTCNN** (*Multi-task Cascaded Convolutional Networks*, paquete `mtcnn==1.0.0`), una arquitectura en cascada de tres etapas convolucionales diseñada para localizar rostros en imágenes RGB. En `apps/api` sustituye al clasificador Haar Cascade usado en las pruebas locales iniciales por ofrecer mayor estabilidad frente a variaciones de iluminación y ángulo.

### 2. Clasificación de emociones: CNN sobre FER2013
La clasificación de expresiones faciales se realiza mediante una **Red Neuronal Convolucional (CNN)** entrenada en **Google Colab** utilizando la **GPU** provista por la plataforma a partir del script `apps/api/modelo/entrenar_cnn_fer2013.py` y el conjunto de datos **FER2013** (~35,000 imágenes en escala de grises de `48x48` píxeles distribuidas en 7 clases: `Enojo`, `Disgusto`, `Felicidad`, `Miedo`, `Neutral`, `Sorpresa` y `Tristeza`).

Estructura de la red definida en `apps/api/modelo/entrenar_cnn_fer2013.py`:

- **Entrada y preprocesamiento integrado:** Tensor `(48, 48, 1)` seguido de una capa `Rescaling(1/255)`.
- **Aumento de datos (*data augmentation*, activo solo durante entrenamiento):** `RandomFlip('horizontal')`, `RandomRotation(0.05)`, `RandomZoom(0.1)`, `RandomTranslation(0.1, 0.1)` y `RandomContrast(0.2)`.
- **Extractor de características:** 4 bloques convolucionales con **32, 64, 128 y 256 filtros** (`3x3`, `padding='same'`), cada uno compuesto por:
  `Conv2D` → `BatchNormalization` → `ReLU` → `Conv2D` → `BatchNormalization` → `ReLU` → `MaxPooling2D` → `Dropout(0.25)`.
- **Clasificador denso:** `Flatten` → `Dense(256)` → `BatchNormalization` → `ReLU` → `Dropout(0.5)` → `Dense(7, activation='softmax')`.
- **Estrategia de entrenamiento:** Optimizador `Adam(1e-3)`, función de pérdida `sparse_categorical_crossentropy`, partición 90/10 para entrenamiento y validación, sobremuestreo de clases minoritarias (`MIN_POR_CLASE = 2000`), ponderación por clase (`class_weight`) y callbacks `ModelCheckpoint`, `ReduceLROnPlateau` y `EarlyStopping`.

Como resultado del entrenamiento en Colab se exportaron los archivos `modelo_emociones.keras` y `emociones.json`, almacenados en `apps/api/modelo/` y utilizados tanto por el servicio de producción (`apps/api/app/main.py`) como por el prototipo de escritorio (`apps/api/modelo/reconocimiento_cnn.py`).

### Scripts de entrenamiento y prueba local (`apps/api/modelo/`)

- **`apps/api/modelo/entrenar_cnn_fer2013.py`**: Script con el que se entrenó el modelo de reconocimiento. Carga el dataset FER2013 (`train/` y `test/`), construye y entrena la CNN, genera las gráficas `curvas_entrenamiento.png` y `matriz_confusion.png`, y exporta `modelo_emociones.keras` junto con `emociones.json`.
- **`apps/api/modelo/reconocimiento_cnn.py`**: Prototipo de escritorio en Python que carga el modelo entrenado y evalúa la cámara web local en tiempo real usando OpenCV (`haarcascade_frontalface_default.xml`), suavizado temporal sobre los últimos 8 cuadros y barras de probabilidad en pantalla.

---

## Despliegue en la nube

Para facilitar el acceso desde cualquier computadora o dispositivo móvil sin configuración previa, el sistema se encuentra desplegado de forma separada:

- **Frontend en Netlify** (`netlify.toml`): Compila la aplicación Vue en `apps/web` (`npm run build` sobre Node 22) y sirve los archivos estáticos desde `dist/` sobre HTTPS (requisito indispensable de los navegadores modernos para permitir el uso de la cámara web).
- **Backend en Render** (`apps/api/Dockerfile`): Ejecuta el contenedor con Python 3.12 y Uvicorn (`uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1`), exponiendo la API de inferencia y restringiendo el acceso CORS mediante la variable `ALLOWED_ORIGINS`.

---

## Requisitos y dependencias

### Requisitos generales del sistema
- **Python 3.12** (entorno recomendado para la API, coincidente con el `Dockerfile`).
- **Node.js 22** y **npm** (entorno especificado en `netlify.toml` para el frontend).
- **Docker** (opcional, si se desea levantar la API en contenedor).
- Navegador web moderno con soporte de WebRTC (`getUserMedia`) y cámara web conectada.

### Dependencias del backend (`apps/api/requirements.txt`)

| Paquete | Versión | Uso |
| :--- | :--- | :--- |
| `fastapi` | `0.166.0` | Framework de la API REST |
| `uvicorn[standard]` | `0.56.0` | Servidor ASGI |
| `python-multipart` | última compatible | Recepción de imágenes `multipart/form-data` |
| `tensorflow-cpu` | `2.21.0` | Ejecución del modelo CNN |
| `keras` | `3.16.0` | Carga e inferencia del archivo `.keras` |
| `mtcnn` | `1.0.0` | Detección facial en cuadros RGB |
| `opencv-python-headless` | `5.1.0.95` | Decodificación y preprocesamiento de imagen |
| `numpy` | `2.4.6` | Operaciones matriciales y tensores |

> En sistemas Linux basados en Debian/Ubuntu (como el contenedor `python:3.12-slim`) se requiere además la librería de sistema `libglib2.0-0`.

### Dependencias del frontend (`apps/web/package.json`)

| Paquete | Versión | Tipo |
| :--- | :--- | :--- |
| `vue` | `^3.5.0` | Dependencia de ejecución |
| `vite` | `^6.0.0` | Herramienta de desarrollo y empaquetado |
| `@vitejs/plugin-vue` | `^5.2.0` | Soporte de Single File Components (`.vue`) |

### Dependencias de los scripts de entrenamiento y prueba local
Para ejecutar `apps/api/modelo/entrenar_cnn_fer2013.py` o `apps/api/modelo/reconocimiento_cnn.py` de forma independiente:
- `tensorflow`
- `opencv-python`
- `numpy`
- `matplotlib` (requerido por `entrenar_cnn_fer2013.py` para generar gráficas)

---

## Instalación y ejecución local

### 1. Clonar el repositorio

```bash
git clone <URL_DEL_REPOSITORIO>
cd emotion-lens
```

### 2. Iniciar el backend (`apps/api`)

#### Opción A: Entorno virtual de Python

```bash
cd apps/api
python3.12 -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Por defecto, la API permite peticiones CORS desde `http://localhost:5173`. Si se requiere habilitar otros orígenes, definir la variable `ALLOWED_ORIGINS` separada por comas:

```bash
export ALLOWED_ORIGINS="http://localhost:5173,http://127.0.0.1:5173"
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Para comprobar que el servidor cargó correctamente el modelo:

```bash
curl http://localhost:8000/health
```

#### Opción B: Contenedor Docker

```bash
cd apps/api
docker build -t emotionlens-api .
docker run -p 8000:8000 -e ALLOWED_ORIGINS="http://localhost:5173" emotionlens-api
```

### 3. Iniciar el frontend (`apps/web`)

En otra terminal:

```bash
cd apps/web
npm install
cp .env.example .env
```

Editar `apps/web/.env` para conectar con el backend local:

```env
VITE_USE_MOCK=false
VITE_API_URL=http://localhost:8000
```

> Si se desea probar únicamente la interfaz gráfica sin levantar el backend de TensorFlow, dejar `VITE_USE_MOCK=true`.

Iniciar el servidor de desarrollo:

```bash
npm run dev
```

Abrir en el navegador `http://localhost:5173`.

---

## Ejecución de los scripts auxiliares (opcional)

### Reentrenar la CNN (`apps/api/modelo/entrenar_cnn_fer2013.py`)

1. Descargar el dataset **FER2013** desde Kaggle (`msambare/fer2013`) y descomprimirlo en `apps/api/modelo/fer2013/` (o en la ruta de trabajo de Google Colab) con la estructura `fer2013/train/<clase>/` y `fer2013/test/<clase>/`.
2. Instalar dependencias y ejecutar el script (se recomienda utilizar **Google Colab con GPU**, ya que en CPU cada época toma varios minutos):

```bash
cd apps/api/modelo
pip install tensorflow opencv-python numpy matplotlib
python entrenar_cnn_fer2013.py
```

Al terminar se generarán `modelo_emociones.keras`, `emociones.json`, `curvas_entrenamiento.png` y `matriz_confusion.png` en el directorio de ejecución. Si se ejecutó en Colab, colocar `modelo_emociones.keras` y `emociones.json` dentro de `apps/api/modelo/` para que los consuman la API y el script local.

### Prueba directa con OpenCV (`apps/api/modelo/reconocimiento_cnn.py`)

Ejecutar desde `apps/api/modelo/`, donde ya residen `modelo_emociones.keras` y `emociones.json`:

```bash
cd apps/api/modelo
pip install tensorflow opencv-python numpy
python reconocimiento_cnn.py
```

La ventana de video se cierra presionando la tecla `Esc`. *(Nota: el script utiliza el backend `cv2.CAP_DSHOW` orientado a Windows; en macOS o Linux puede ajustarse a `cv2.VideoCapture(0)`).*
