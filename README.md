<div align="center">

# 🎓 FaceCheck

### Control de asistencia en tiempo real por reconocimiento facial

**Visión por Ordenador I · ICAI · Universidad Pontificia Comillas**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5%20contrib-5C3EE8?logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-SVM%20%C2%B7%20k--NN-F7931E?logo=scikitlearn&logoColor=white)
![CPU](https://img.shields.io/badge/ejecuci%C3%B3n-CPU-2E7D32)

*Una cámara fija en la puerta del aula que pasa lista sola: el profesor la desbloquea con una tarjeta,<br>y cada alumno que entra queda anotado con su hora de entrada.*

</div>

---

## ✨ Qué hace

- 🔐 **Desbloqueo con tarjeta llave**: el profesor enseña una tarjeta impresa y la gira según una secuencia secreta. Se detecta con **SIFT + test de Lowe + homografía RANSAC**.
- 🙂 **Detección de caras con Viola-Jones** (cascada de Haar de OpenCV).
- 🧠 **Reconocimiento con una red preentrenada (SFace)**, que convierte cada cara en un vector de 128 números, clasificado con **SVM** o **k-NN**.
- 🚫 **Filtro de desconocidos**: si una cara no se parece lo suficiente a nadie registrado, no se le asigna ningún nombre.
- 👥 **Varias personas a la vez**, cada una seguida entre fotogramas con su propia **pista** (IoU).
- ✅ **Confirmación en varios fotogramas**: nadie se anota por un fotograma suelto.
- 📄 **Lista de asistencia en CSV** con nombre y hora de entrada.

---

## 🔄 Cómo funciona

```mermaid
flowchart LR
    subgraph Antes["🛠️ Antes de la sesión"]
        direction TB
        R["📁 Registro<br/><sub>fotos → vectores</sub>"] --> M["💾 Modelos<br/><sub>SVM · k-NN · medias</sub>"]
    end

    subgraph D["🔐 Modo desbloqueo"]
        direction LR
        S["SIFT + Lowe"] --> H["Homografía<br/>RANSAC"] --> Q["Secuencia<br/>0° → 90° → 180°"]
    end

    subgraph L["📋 Modo reconocimiento"]
        direction LR
        V["Viola-Jones"] --> F["SFace<br/><sub>vector 128</sub>"] --> C["¿Desconocido?<br/>SVM / k-NN"] --> P["Pistas<br/><sub>IoU · media</sub>"] --> A["✅ Lista<br/><sub>CSV</sub>"]
    end

    M --> L
    Q -- desbloqueado --> V
```

`main.py` es una máquina de **dos estados**: empieza **bloqueado**, buscando solo la tarjeta, y al completar la secuencia pasa a **pasar lista** hasta que se pulsa `q`.

---

## 🚀 Puesta en marcha

### 1. Instalación

```bash
git clone https://github.com/ACB0te/Real-Time-Facial-Recognition-Attendance-Control.git
cd Real-Time-Facial-Recognition-Attendance-Control

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

En Windows, tras clonar y entrar en el repositorio, ejecuta en PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

> ⚠️ Usa **`opencv-contrib-python` 5**, que es lo que instala el `requirements.txt`. Con el paquete básico `opencv-python` 5, `cv2.CascadeClassifier` no existe. No instales los dos paquetes a la vez.

Los modelos que no dependen de vuestras caras ya vienen en el repositorio: la red **SFace** (`modelos/SFace/`), la **cascada de Haar** (`modelos/`) y la **imagen de la llave** (`modelos/llave/llave.png`).

#### Configurar la cámara en Windows

[`main.py`](main.py) ya está preparado para Windows. Empieza por la cámara con **índice `0`**, que suele ser la webcam integrada. Abre la cámara con **`cv2.CAP_ANY`** para que OpenCV elija un backend disponible en Windows. En macOS usa **`cv2.CAP_AVFOUNDATION`** y el índice **`1`**, porque en el Mac de desarrollo la cámara `0` era virtual.

Si en Windows no se abre la cámara correcta o la imagen sale negra, busca la línea `CAMARA = 1 if platform == "darwin" else 0` en el bloque **Configuración** de `main.py` y cambia el último `0` por `1` u otro índice. El backend se selecciona automáticamente.

### 2. Registro de las caras

Crea una carpeta por persona dentro de `datos/`, con sus fotos:

```
datos/
├── alejandro/   foto1.jpg  foto2.jpg  ...
├── daniel/      ...
└── ...
```

```bash
python registro.py
```

Saca un vector de cada foto en la que se detecta **exactamente una cara** (las demás se descartan), entrena la SVM, guarda los vectores para el k-NN y dibuja los vectores en 2D con PCA, con un color por persona.

> 💡 Se recomiendan **10 o más fotos por persona**, con variaciones de pose y de luz, y un número parecido para todos. La SVM necesita al menos 2 personas y, como mínimo, 2 vectores por persona.

### 3. ¡A pasar lista!

```bash
python main.py
```

1. 🖨️ Imprime `modelos/llave/llave.png`.
2. 🔐 Enséñala a la cámara y colócala en cada posición de la clave (**0° → 90° → 180°**, en sentido horario), manteniéndola quieta un momento en cada una. Si te equivocas de posición, la secuencia vuelve a empezar.
3. 🟢 Una vez desbloqueado, las caras aparecen en **naranja** mientras se decide, en **verde** al confirmarse y en **rojo** si son desconocidas.
4. ⏹️ Pulsa **`q`** para salir. La lista se guarda en `asistencia/AAAA-MM-DD_HH-MM.csv`:

```csv
nombre,hora_entrada
daniel,11:23:05
alejandro,11:23:41
```

### 📐 Calibración de la cámara (opcional)

Con fotos de un tablero de ajedrez en `calibracion/fotos_chessboard/`:

```bash
python calibrar_camara.py --columnas 8 --filas 6 --lado-mm 30
```

`--columnas` y `--filas` son las **esquinas interiores** del tablero. El resultado (matriz intrínseca, distorsión y RMSE de reproyección) se guarda en `calibracion/resultado/parametros.npz`.

---

## ⚙️ Configuración

Arriba de `main.py`:

| Variable | Por defecto | Qué es |
|---|---|---|
| `METODO` | `"svm"` | Clasificador: `"svm"` o `"knn"` |
| `CLAVE` | `(0, 90, 180)` | Contraseña de la tarjeta (dos posiciones seguidas no pueden ser iguales) |
| `CAMARA` | `1` en macOS, `0` en Windows y Linux | Índice de la cámara. Consulta [cómo ajustarlo](#configurar-la-cámara-en-windows). |

### Parámetros principales

| Bloque | Parámetro | Valor |
|---|---|---|
| **Viola-Jones** | factor de escala · `minNeighbors` · tamaño mínimo | 1,1 · 5 · 80 px |
| **SFace** | margen del recorte · entrada · vector | 10 % · 112×112 · 128 |
| **Desconocido** | similitud del coseno mínima con la media de una persona | 0,4 |
| **Pistas** | IoU mínimo · fotogramas sin ver antes de borrar | 0,3 · 10 |
| **Confirmación** | fotogramas mínimos · media mínima · margen sobre el segundo | 8 · 0,4 · 0,15 |
| **Tarjeta** | razón de Lowe · inliers mínimos · umbral RANSAC | 0,75 · 15 · 5 px |
| **Secuencia** | fotogramas seguidos por paso · tolerancia de ángulo | 8 · ±25° |

---

## 🗂️ Estructura

```
.
├── main.py                       # Bucle en directo: modo desbloqueo → modo reconocimiento
├── registro.py                   # Vectores del registro, entrenamiento de la SVM y k-NN
├── calibrar_camara.py            # Calibración con tablero de ajedrez
├── requirements.txt
├── modelos/
│   ├── SFace/                    # Red de reconocimiento (.onnx)
│   ├── haarcascade_frontalface_default.xml
│   ├── llave/llave.png           # Imagen de la tarjeta llave
│   ├── svm/  knn/                # Se generan con registro.py (no se suben)
└── src/
    ├── desbloqueo/
    │   ├── tarjeta.py            # SIFT, Lowe, RANSAC y ángulo de la tarjeta
    │   └── secuencia.py          # Pasos de la contraseña y reinicio
    ├── reconocimiento_caras/
    │   ├── deteccion.py          # Viola-Jones
    │   ├── embbedings.py         # SFace, SVM, k-NN y medias
    │   └── reconocimiento.py     # Procesar un fotograma y dibujar las pistas
    ├── decision/
    │   ├── pista.py              # Una cara seguida entre fotogramas
    │   ├── seguimiento.py        # IoU y emparejamiento recuadro-pista
    │   └── asistencia.py         # Seguidor: decide quién ha entrado y guarda el CSV
    └── utils/
        └── representacion_vectores.py   # Gráfico PCA de los vectores
```

---

## 🧠 Detalles del diseño

<details>
<summary><b>¿Por qué se decide con la media y no con la suma?</b></summary>

La suma de probabilidades crece mientras la cara siga delante de la cámara, así que una ventaja pequeña (por ejemplo, 0,20 frente a 0,15) acabaría superando cualquier umbral solo por acumulación. La **media por fotograma** no crece con el tiempo: una persona solo se confirma si el clasificador la favorece con claridad.
</details>

<details>
<summary><b>¿Por qué hace falta el filtro de desconocido?</b></summary>

La SVM **siempre** elige a alguien, aunque la cara no se parezca a nadie (o ni siquiera sea una cara, como un falso positivo de Viola-Jones). Antes de clasificar, se compara la cara con el vector medio de cada persona: si la mayor similitud del coseno no llega a 0,4, se marca como desconocida.
</details>

<details>
<summary><b>¿Cómo se sabe en qué posición está la tarjeta?</b></summary>

Con la homografía estimada por RANSAC se proyectan las cuatro esquinas de la llave sobre el fotograma, y el ángulo del borde superior se redondea a 0°, 90°, 180° o 270°. Una posición solo cuenta como paso si se mantiene **8 fotogramas seguidos**, así que las posiciones intermedias al girar la tarjeta no cuentan.
</details>

---

## 🔒 Privacidad

Las caras son **datos biométricos** (artículo 9 del RGPD). Solo se han registrado miembros del grupo, con su consentimiento. Las fotos (`datos/`), los modelos entrenados (`modelos/svm/`, `modelos/knn/`) y las listas de asistencia (`asistencia/`) están en el `.gitignore` y **nunca se suben al repositorio**.

---

<div align="center">

**Daniel Carrasco · Alejandro Corredera**<br>
3.º de Ingeniería Matemática e Inteligencia Artificial · Curso 2026/27

</div>
