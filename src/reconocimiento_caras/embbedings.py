import cv2
import numpy as np
from pathlib import Path
import joblib
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV

# Ajusta la ruta a donde tengáis el modelo
RUTA_SFACE = Path(__file__).resolve().parents[2] / "modelos" / "SFace" / "face_recognition_sface_2021dec.onnx"
red = cv2.FaceRecognizerSF.create(str(RUTA_SFACE), "")
# Carpeta donde se guarda el modelo de knn
CARPETA_KNN = Path(__file__).resolve().parents[2] / "modelos" / "knn"
# Carpeta donde se guarda el svm
CARPETA_SVM = Path(__file__).resolve().parents[2] / "modelos" / "svm"

def sacar_vector(frame, caja, margen=0.1):
    """
    Saca el vector (embedding) de una cara.

    frame: imagen BGR completa
    caja:  (x, y, w, h) que devuelve viola_jones
    Devuelve: vector de 128 números con norma 1
    """
    x, y, w, h = caja
    m = int(margen * w)
    x0, y0 = max(0, x - m), max(0, y - m) #LLega muy ampliada de viola-jons
    recorte = frame[y0:y + h + m, x0:x + w + m]

    cara = cv2.resize(recorte, (112, 112))     # tamaño de entrada de SFace
    vector = red.feature(cara).flatten()       # (1, 128) → (128,)
    return vector / np.linalg.norm(vector)


#Modelos:



def entrenar_svm(caras, nombre_modelo="svm.joblib"):
    """
    Entrena una SVM con los vectores del registro y la guarda.

    caras: diccionario {nombre: [vector1, vector2, ...]}
    Devuelve: la SVM entrenada
    """
    # 1. Pasar el diccionario a X (vectores) e y (nombres)
    X, y = [], []
    for nombre, vectores in caras.items():
        X.extend(vectores)
        y.extend([nombre] * len(vectores))
    X = np.asarray(X)
    y = np.asarray(y)

    # 2. Entrenar
    # La calibración de probabilidades usa validación cruzada: no puede haber
    # más particiones que vectores tenga la persona con menos fotos.
    _, cuentas = np.unique(y, return_counts=True)
    minimo = int(cuentas.min())
    if minimo < 2:
        raise ValueError("Cada persona necesita al menos 2 vectores para entrenar la SVM")
    if minimo < 5:
        print(f"Aviso: la persona con menos fotos tiene {minimo} vectores (se recomiendan 5 o más)")

    svm = CalibratedClassifierCV(SVC(kernel="linear", C=10), ensemble=False, cv=min(5, minimo))
    svm.fit(X, y)

    # 3. Guardar
    CARPETA_SVM.mkdir(parents=True, exist_ok=True)
    joblib.dump(svm, CARPETA_SVM / nombre_modelo)
    print(f"SVM entrenada con {len(X)} vectores de {len(caras)} personas")

    return svm

def cargar_svm(nombre_modelo="svm.joblib"):
    """Carga la SVM entrenada desde modelos/svm/."""
    return joblib.load(CARPETA_SVM / nombre_modelo)


def probabilidades_svm(svm, vector):
    """
    Probabilidad de cada persona: {nombre: probabilidad}.
    """
    probs = svm.predict_proba(vector.reshape(1, -1))[0]
    return {str(n): float(p) for n, p in zip(svm.classes_, probs)}


def clasificar_svm(svm, vector):
    """
    La persona más probable: (nombre, probabilidad).
    """
    probs = probabilidades_svm(svm, vector)
    nombre = max(probs, key=probs.get)
    return nombre, probs[nombre]

#knn con similitud coseno

def guardar_knn(caras, nombre_archivo="knn.npz"):
    """
    Guarda todos los vectores del registro con sus nombres.

    caras: diccionario {nombre: [vector1, vector2, ...]}
    """
    X, y = [], []
    for nombre, lista in caras.items():
        X.extend(lista)
        y.extend([nombre] * len(lista))

    CARPETA_KNN.mkdir(parents=True, exist_ok=True)
    np.savez(CARPETA_KNN / nombre_archivo, X=np.asarray(X), y=np.asarray(y))
    print(f"Guardados {len(X)} vectores de {len(caras)} personas")


def cargar_knn(nombre_archivo="knn.npz"):
    """Carga los vectores y etiquetas. Devuelve (X, y)."""
    datos = np.load(CARPETA_KNN / nombre_archivo)
    return datos["X"], datos["y"]


def probabilidades_knn(knn, vector, k=5):
    """
    Fracción de los k vecinos que vota a cada persona.

    knn:    (X, y) que devuelve cargar_knn
    vector: vector de 128 de una cara (de sacar_vector)
    Devuelve: {nombre: fracción}
    """
    X, y = knn

    # 1. Similitud con todos y los k más parecidos
    sims = X @ vector
    vecinos = np.argsort(sims)[::-1][:k]

    # 2. Cada vecino suma 1/k a su persona
    probs = {str(n): 0.0 for n in np.unique(y)}
    for i in vecinos:
        probs[str(y[i])] += 1 / k
    return probs


def clasificar_knn(knn, vector, k=5):
    """La persona más votada: (nombre, fracción de votos)."""
    probs = probabilidades_knn(knn, vector, k)
    nombre = max(probs, key=probs.get)
    return nombre, probs[nombre]

#Filtro de desconocidos

def cargar_medias(nombre_archivo="knn.npz"):
    """Vector medio (normalizado) de cada persona registrada: {nombre: vector}."""
    X, y = cargar_knn(nombre_archivo)
    medias = {}
    for nombre in np.unique(y):
        m = X[y == nombre].mean(axis=0)
        medias[str(nombre)] = m / np.linalg.norm(m)
    return medias


def similitud_maxima(medias, vector):
    """Similitud del coseno con la persona registrada más parecida."""
    return max(float(m @ vector) for m in medias.values())