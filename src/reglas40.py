#Reglas del 40
from itertools import combinations
from src.modelo import Accion, VALORES, jugador

ORDEN = {
    valor: i + 1
    for i, valor in enumerate(VALORES)
}

NUMERICAS = {
    valor: ORDEN[valor]
    for valor in VALORES[:7]
}


def captura_igualacion(carta, mesa):
    return [
        (c,)
        for c in mesa
        if c.valor == carta.valor
    ]


def captura_suma(carta, mesa):

    if carta.valor not in NUMERICAS:
        return []

    capturas = []

    for a, b in combinations(mesa, 2):

        if a.valor in NUMERICAS and b.valor in NUMERICAS:

            if NUMERICAS[a.valor] + NUMERICAS[b.valor] == NUMERICAS[carta.valor]:
                capturas.append((a, b))

    return capturas


def captura_escalera(carta, mesa, base):

    restantes = tuple(
        c for c in mesa if c not in base
    )

    def extender(capturadas, disponibles, siguiente):

        opciones = [
            c for c in disponibles
            if ORDEN[c.valor] == siguiente
        ]

        if not opciones:
            return [capturadas]

        resultados = []

        for c in opciones:

            nuevos_disponibles = tuple(
                x for x in disponibles if x != c
            )

            resultados.extend(
                extender(
                    capturadas + (c,),
                    nuevos_disponibles,
                    siguiente + 1
                )
            )

        return resultados

    return extender(
        base,
        restantes,
        ORDEN[carta.valor] + 1
    )


def acciones(estado):

    mano = estado.manos[jugador(estado) - 1]
    legales = []

    for carta in mano:

        bases = (
            captura_igualacion(carta, estado.mesa)
            + captura_suma(carta, estado.mesa)
        )

        if not bases:
            legales.append(Accion(carta))

        else:
            for base in bases:
                for capturas in captura_escalera(
                    carta, estado.mesa, base
                ):
                    legales.append(
                        Accion(carta, capturas)
                    )

    return legales