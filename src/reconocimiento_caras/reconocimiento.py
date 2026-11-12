import cv2

from src.reconocimiento_caras.deteccion import viola_jones
from src.reconocimiento_caras.embbedings import (
    sacar_vector, probabilidades_svm, probabilidades_knn, similitud_maxima,
)


def procesar_frame(frame, modelo, medias, metodo="svm", umbral_sim=0.4, k=3):
    """
    Devuelve [(caja, {nombre: probabilidad}), ...], una por cara.
    Si la cara no se parece lo suficiente a nadie registrado: {"desconocido": 1.0}
    """
    detecciones = []
    for caja in viola_jones(frame):
        v = sacar_vector(frame, caja)
        if similitud_maxima(medias, v) < umbral_sim:
            probs = {"desconocido": 1.0}
        elif metodo == "svm":
            probs = probabilidades_svm(modelo, v)
        else:
            probs = probabilidades_knn(modelo, v, k=k)
        detecciones.append((caja, probs))
    return detecciones


def dibujar_pistas(frame, pistas):
    """Verde: confirmada. Naranja: decidiendo. Rojo: desconocido."""
    for p in pistas:
        if p.sin_ver > 0:          # no se ve en este fotograma
            continue
        x, y, w, h = p.caja
        if p.confirmada and p.nombre == "desconocido":
            color, texto = (0, 0, 255), f"#{p.id} desconocido"
        elif p.confirmada:
            color, texto = (0, 200, 0), f"#{p.id} {p.nombre}"
        else:
            nombre, media = p.mejor()
            color, texto = (0, 165, 255), f"#{p.id} {nombre}? {media:.2f}"
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, texto, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame