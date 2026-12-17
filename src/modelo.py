from dataclasses import dataclass

#Rrepresentacion matematica
VALORES = ("A", "2", "3", "4", "5", "6", "7", "J", "Q", "K")
PALOS = ("C", "D", "T", "P")


@dataclass(frozen=True)
class Carta:
    valor: str
    palo: str

    def __post_init__(self):
        if self.valor not in VALORES or self.palo not in PALOS:
            raise ValueError("Carta inválida")

    def __str__(self):
        return f"{self.valor}{self.palo}"


@dataclass(frozen=True)
# a=(c,R) La carta que tenemos y las cartas que levantamos con ella
class Accion:
    carta: Carta
    capturas: tuple[Carta, ...] = ()


@dataclass(frozen=True)
class Estado:
    manos: tuple[tuple[Carta, ...], ...]
    mesa: tuple[Carta, ...] = ()
    turno: int = 1
    ultima_carta: Carta | None = None
    ultimo_jugador: int | None = None
    vistas: frozenset[Carta] = frozenset()
    puntos: tuple[int, int] = (0, 0)
    carton: tuple[int, int] = (0, 0)


def crear_baraja():
    return tuple(
        Carta(valor, palo)
        for valor in VALORES
        for palo in PALOS
    )


def estado_inicial():
    manos = (
        tuple(Carta(v, "C") for v in ("K", "A", "5", "2", "7")),
        tuple(Carta(v, "D") for v in ("J", "4", "6", "Q", "A")),
        tuple(Carta(v, "T") for v in ("3", "7", "5", "K", "2")),
        tuple(Carta(v, "P") for v in ("6", "J", "4", "3", "Q")),
    )

    return Estado(manos=manos)


def jugador(estado):
    return estado.turno


def equipo(numero_jugador):
#A que equipo pertenece
    if numero_jugador in (1, 3):
        return "MAX"

    if numero_jugador in (2, 4):
        return "MIN"

    raise ValueError("Jugador inválido")