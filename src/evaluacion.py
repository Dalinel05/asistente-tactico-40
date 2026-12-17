from itertools import combinations
from src.modelo import Estado, equipo
from src.reglas40 import ORDEN, NUMERICAS, acciones
from src.transiciones import detectar_caida 

PESO_PUNTOS = 1.0
PESO_CARTON = 0.20
PESO_RIESGO = 2.0
PESO_SINERGIA = 0.25

def es_terminal(estado: Estado):
    return all(len(mano) == 0 for mano in estado.manos)

def utilidad(estado: Estado):

    puntos = estado.puntos[0] - estado.puntos[1]
    carton = estado.carton[0] - estado.carton[1]

    return PESO_PUNTOS * puntos + PESO_CARTON * carton

def riesgo_caida(estado: Estado):

    for accion in acciones(estado):
        if detectar_caida(estado, accion):
            if equipo(estado.turno) == "MIN":
                return 1
            return -1

    return 0

def sinergia_mano(mano):
    sinergia = 0

    for a, b in combinations(mano, 2):

        consecutivas = (abs(ORDEN[a.valor] - ORDEN[b.valor]) == 1)
        suma_valida = (a.valor in NUMERICAS and b.valor in NUMERICAS and NUMERICAS[a.valor] + NUMERICAS[b.valor] <= 7)
        if consecutivas or suma_valida:
            sinergia += 1

    return sinergia

def evaluar(estado: Estado):

    puntos = estado.puntos[0] - estado.puntos[1]
    carton = estado.carton[0] - estado.carton[1]
    riesgo = riesgo_caida(estado)
    sinergia_max = (sinergia_mano(estado.manos[0]) + sinergia_mano(estado.manos[2]))
    sinergia_min = (sinergia_mano(estado.manos[1]) + sinergia_mano(estado.manos[3]))
    sinergia = sinergia_max - sinergia_min

    return (PESO_PUNTOS * puntos + PESO_CARTON * carton - PESO_RIESGO * riesgo + PESO_SINERGIA * sinergia)   