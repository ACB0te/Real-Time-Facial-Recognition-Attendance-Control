"""
Contraseña de la tarjeta llave: una secuencia de posiciones (0, 90, 180, 270).

La clase Secuencia recibe la posición de la tarjeta en cada fotograma y dice
cuándo se ha completado la secuencia. Si un paso no es el que toca, vuelve a empezar.
"""


class Secuencia:

    def __init__(self, clave=(0, 180, 90), estable=8):
        """
        clave:   posiciones que hay que hacer, en orden (dos seguidas no pueden ser iguales)
        estable: fotogramas seguidos que hay que ver una posición para que cuente como paso
        """
        self.clave = list(clave)
        self.estable = estable

        self.paso = 0                  # cuántos pasos llevamos bien
        self.ultima_aceptada = None    # posición del último paso dado
        self.candidata = None          # posición que se está viendo ahora
        self.cuenta = 0                # fotogramas seguidos viendo la candidata
        self.desbloqueado = False

    def actualizar(self, posicion):
        """
        Se llama una vez por fotograma.

        posicion: 0, 90, 180 o 270, o None (no se ve la tarjeta o está a medio girar)
        Devuelve: True si ya está desbloqueado
        """
        if self.desbloqueado or posicion is None:
            return self.desbloqueado

        # Contar cuántos fotogramas seguidos se ve la misma posición
        if posicion == self.candidata:
            self.cuenta += 1
        else:
            self.candidata = posicion
            self.cuenta = 1

        # Justo cuando llega a ser estable, cuenta como paso (una sola vez)
        if self.cuenta == self.estable:
            self._paso_detectado(posicion)

        return self.desbloqueado

    def _paso_detectado(self, posicion):
        # Sigue en la misma posición que el paso anterior: no es un paso nuevo
        if posicion == self.ultima_aceptada:
            return

        if posicion == self.clave[self.paso]:
            # Paso correcto
            self.paso += 1
            self.ultima_aceptada = posicion
            if self.paso == len(self.clave):
                self.desbloqueado = True
        else:
            # Paso equivocado: se reinicia. Si esta posición es la primera de la clave,
            # cuenta ya como el primer paso del nuevo intento.
            self.reiniciar()
            if posicion == self.clave[0]:
                self.paso = 1
                self.ultima_aceptada = posicion

    def reiniciar(self):
        self.paso = 0
        self.ultima_aceptada = None

    def progreso(self):
        """Texto para mostrar en pantalla, p. ej. 'Paso 2/3'."""
        if self.desbloqueado:
            return "Desbloqueado"
        return f"Paso {self.paso}/{len(self.clave)}"