"""
Detección de la tarjeta llave con SIFT + homografía (RANSAC).

detectar_tarjeta() mira UN fotograma: dice si la tarjeta está, dónde y con qué giro.
"""

from pathlib import Path

import cv2
import numpy as np

RUTA_LLAVE = Path(__file__).resolve().parents[2] / "modelos" / "llave" / "llave.png"

sift = cv2.SIFT_create()
emparejador = cv2.BFMatcher(cv2.NORM_L2)


def cargar_llave(ruta=RUTA_LLAVE, ancho_max=600):
    """
    Carga la imagen de la llave y saca su SIFT (una sola vez, al arrancar).

    Devuelve: diccionario con los puntos clave, los descriptores y las 4 esquinas de la llave
    """
    img = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"No encuentro la llave en {ruta}")

    # Si la imagen es muy grande, se reduce: más píxeles = más puntos y más lento
    if img.shape[1] > ancho_max:
        escala = ancho_max / img.shape[1]
        img = cv2.resize(img, None, fx=escala, fy=escala)

    puntos, descriptores = sift.detectAndCompute(img, None)
    h, w = img.shape
    # Esquinas en orden: sup-izq, sup-der, inf-der, inf-izq (forma que pide perspectiveTransform)
    esquinas = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)

    print(f"Llave cargada: {len(puntos)} puntos SIFT")
    return {"puntos": puntos, "descriptores": descriptores, "esquinas": esquinas}


def detectar_tarjeta(frame, llave, ancho_trabajo=640, ratio=0.75, min_inliers=15):
    """
    Busca la tarjeta en un fotograma.

    Devuelve None si no está, o un diccionario con:
        esquinas: las 4 esquinas de la tarjeta en el fotograma
        angulo:   giro en grados [0, 360), sentido horario
        inliers:  nº de emparejamientos que cumplen la homografía
    """
    # 1. Reducir el fotograma (SIFT a 1280x720 es lento) y pasar a gris
    escala = ancho_trabajo / frame.shape[1]
    pequeno = cv2.resize(frame, None, fx=escala, fy=escala)
    gris = cv2.cvtColor(pequeno, cv2.COLOR_BGR2GRAY)

    # 2. SIFT del fotograma
    puntos, descriptores = sift.detectAndCompute(gris, None)
    if descriptores is None or len(descriptores) < 2:
        return None

    # 3. Emparejar con la llave y test de razón de Lowe
    parejas = emparejador.knnMatch(llave["descriptores"], descriptores, k=2)
    buenas = [m for m, n in (p for p in parejas if len(p) == 2) if m.distance < ratio * n.distance]
    if len(buenas) < min_inliers:
        return None

    # 4. Homografía con RANSAC: llave -> fotograma
    origen = np.float32([llave["puntos"][m.queryIdx].pt for m in buenas]).reshape(-1, 1, 2)
    destino = np.float32([puntos[m.trainIdx].pt for m in buenas]).reshape(-1, 1, 2)
    H, mascara = cv2.findHomography(origen, destino, cv2.RANSAC, 5.0)
    if H is None or int(mascara.sum()) < min_inliers:
        return None

    # 5. Esquinas de la llave proyectadas en el fotograma (y de vuelta al tamaño original)
    esquinas = cv2.perspectiveTransform(llave["esquinas"], H) / escala
    if not cv2.isContourConvex(esquinas.astype(np.int32)):   # forma imposible: homografía mala
        return None

    # 6. Ángulo del borde superior (sup-izq -> sup-der). En imagen, y va hacia abajo: positivo = horario
    (x0, y0), (x1, y1) = esquinas[0, 0], esquinas[1, 0]
    angulo = round(float(np.degrees(np.arctan2(y1 - y0, x1 - x0))), 1) % 360

    return {"esquinas": esquinas, "angulo": angulo, "inliers": int(mascara.sum())}


def posicion(angulo, tolerancia=25):
    """Redondea el ángulo a 0, 90, 180 o 270. Si está a medio girar, devuelve None."""
    mas_cercana = int(round(angulo / 90)) % 4 * 90
    diferencia = abs((angulo - mas_cercana + 180) % 360 - 180)
    return mas_cercana if diferencia <= tolerancia else None


def dibujar_tarjeta(frame, tarjeta, texto=""):
    """Dibuja el contorno de la tarjeta y un texto encima."""
    esquinas = tarjeta["esquinas"].astype(np.int32)
    cv2.polylines(frame, [esquinas], True, (255, 0, 255), 3)
    x, y = esquinas[0, 0]
    cv2.putText(frame, texto, (int(x), int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    return frame