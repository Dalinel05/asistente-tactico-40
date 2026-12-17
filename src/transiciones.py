from dataclasses import replace
from src.modelo import Estado, Accion, equipo


def siguiente_jugador(numero_jugador):
    return (numero_jugador % 4) + 1

def detectar_caida(estado, accion):
    return (estado.ultimo_jugador is not None and equipo(estado.ultimo_jugador) != equipo(estado.turno) and estado.ultima_carta in accion.capturas)

def detectar_limpia(accion, mesa_nueva):
    return bool(accion.capturas) and not mesa_nueva

def resultado(estado: Estado, accion: Accion) -> Estado:

    carta = accion.carta
    capturas = accion.capturas
    turno = estado.turno
    manos = list(estado.manos)
    puntos = list(estado.puntos)
    carton = list(estado.carton)

    indice_jugador = turno - 1
    indice_equipo = 0 if equipo(turno) == "MAX" else 1

    # Retirar la carta de la mano
    manos[indice_jugador] = tuple(c for c in manos[indice_jugador] if c != carta)

    # Actualizar la mesa
    if capturas:
        mesa_nueva = tuple(c for c in estado.mesa if c not in capturas)

        # Actualizar carton
        carton[indice_equipo] += len(capturas) + 1

        # Actualizar puntos
        if detectar_caida(estado, accion):
            puntos[indice_equipo] += 2

        if detectar_limpia(accion, mesa_nueva):
            puntos[indice_equipo] += 2

    else:
        mesa_nueva = estado.mesa + (carta,)

    # Actualizar memoria
    vistas = estado.vistas.union(estado.mesa, (carta,))

    # Generar un nuevo estado
    return replace(estado, manos=tuple(manos), mesa=mesa_nueva, turno=siguiente_jugador(turno),ultima_carta=carta,ultimo_jugador=turno,
        vistas=vistas,puntos=tuple(puntos),carton=tuple(carton))