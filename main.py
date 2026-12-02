from collections import deque
from sys import platform
from time import perf_counter

import cv2

from src.reconocimiento_caras.embbedings import cargar_svm, cargar_knn, cargar_medias
from src.reconocimiento_caras.reconocimiento import procesar_frame, dibujar_pistas
from src.decision.asistencia import Seguidor
from src.desbloqueo.tarjeta import cargar_llave, detectar_tarjeta, posicion, dibujar_tarjeta
from src.desbloqueo.secuencia import Secuencia

# ---------------------------------------------------------------- Configuración
METODO = "svm"           # o "knn"
CLAVE = (0, 90, 180)     # posiciones de la tarjeta, en orden
CAMARA = 1 if platform == "darwin" else 0

# ---------------------------------------------------------------- Carga (una vez)
modelo = cargar_svm() if METODO == "svm" else cargar_knn()
medias = cargar_medias()
seguidor = Seguidor()

llave = cargar_llave()
secuencia = Secuencia(clave=CLAVE)


def escribir(frame, texto, color):
    """Barra de estado arriba a la izquierda."""
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 45), (0, 0, 0), -1)
    cv2.putText(frame, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


def dibujar_fps(frame, tiempos):
    """Superpone la tasa de procesamiento de los últimos fotogramas."""
    texto = "FPS: --"
    if len(tiempos) > 1:
        fps = (len(tiempos) - 1) / (tiempos[-1] - tiempos[0])
        texto = f"FPS: {fps:.1f}"

    fuente = cv2.FONT_HERSHEY_SIMPLEX
    (ancho, _), _ = cv2.getTextSize(texto, fuente, 0.8, 2)
    cv2.putText(frame, texto, (frame.shape[1] - ancho - 10, 30), fuente, 0.8, (255, 255, 255), 2)


def modo_desbloqueo(frame):
    """Busca la tarjeta y avanza la secuencia. Devuelve True al desbloquear."""
    tarjeta = detectar_tarjeta(frame, llave)
    pos = posicion(tarjeta["angulo"]) if tarjeta else None
    if tarjeta:
        dibujar_tarjeta(frame, tarjeta, f"{pos}" if pos is not None else "...")

    desbloqueado = secuencia.actualizar(pos)
    escribir(frame, f"BLOQUEADO  |  {secuencia.progreso()}", (0, 0, 255))
    return desbloqueado


def modo_reconocimiento(frame):
    """Reconoce las caras y apunta a quien entra."""
    detecciones = procesar_frame(frame, modelo, medias, metodo=METODO)
    for nombre in seguidor.actualizar(detecciones):
        print(f"{nombre} ha entrado")

    dibujar_pistas(frame, seguidor.pistas)
    escribir(frame, f"PASANDO LISTA  |  Presentes: {len(seguidor.asistencia)}", (0, 200, 0))


# ---------------------------------------------------------------- Bucle
backend = cv2.CAP_AVFOUNDATION if platform == "darwin" else cv2.CAP_ANY
cap = cv2.VideoCapture(CAMARA, backend)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)   # 1920x1080 es más lento de procesar
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

modo = "desbloqueo"
tiempos = deque(maxlen=15)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    if modo == "desbloqueo":
        if modo_desbloqueo(frame):
            modo = "reconocimiento"
            print("Sistema desbloqueado: empieza a pasar lista")
    else:
        modo_reconocimiento(frame)

    tiempos.append(perf_counter())
    dibujar_fps(frame, tiempos)
    cv2.imshow("FaceCheck", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

if modo == "reconocimiento":
    print("Asistencia guardada en", seguidor.guardar_csv())
