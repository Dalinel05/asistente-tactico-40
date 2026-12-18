from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
import random
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# =============================================================================
# 1. MODELO FORMAL DEL 40 (SEMANA 11)
# =============================================================================

VALORES: Tuple[str, ...] = ("A", "2", "3", "4", "5", "6", "7", "J", "Q", "K")
PALOS: Tuple[str, ...] = ("♥", "♦", "♣", "♠")

# Orden exclusivo para construir escaleras (A-2-3-4-5-6-7-J-Q-K).
ORDEN_ESCALERA: Dict[str, int] = {v: i + 1 for i, v in enumerate(VALORES)}

# Valor numérico exclusivo para capturas por suma (figuras NO se suman).
VALOR_SUMA: Dict[str, Optional[int]] = {
    "A": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "J": None,
    "Q": None,
    "K": None,
}

# Alias de entrada aceptados en consola para facilitar digitación rápida.
# Convención: "C" representa Corazones (♥) en español (no Clubs en inglés);
# "T" representa Tréboles (♣) y "P"/"S" representan Picas/Spades (♠).
ALIAS_PALO: Dict[str, str] = {
    "♥": "♥", "H": "♥", "C": "♥",
    "♦": "♦", "D": "♦",
    "♣": "♣", "T": "♣",
    "♠": "♠", "S": "♠", "P": "♠",
}

# Equipos 2 vs. 2: J1 y J3 pertenecen a MAX; J2 y J4 pertenecen a MIN.
EQUIPO_MAX = frozenset({1, 3})
EQUIPO_MIN = frozenset({2, 4})


@dataclass(frozen=True)
class Carta:
    """Carta individual de la baraja de 40 (producto cartesiano V x P)."""

    valor: str
    palo: str

    def __post_init__(self) -> None:
        v = self.valor.upper()
        if v not in ORDEN_ESCALERA:
            raise ValueError(f"Valor de carta inválido: {self.valor!r}. Use {VALORES}.")
        if self.palo not in PALOS:
            raise ValueError(f"Palo inválido: {self.palo!r}. Use {PALOS}.")
        object.__setattr__(self, "valor", v)

    @property
    def orden(self) -> int:
        return ORDEN_ESCALERA[self.valor]

    @property
    def valor_suma(self) -> Optional[int]:
        return VALOR_SUMA[self.valor]

    def __str__(self) -> str:
        return f"{self.valor}{self.palo}"


@dataclass(frozen=True)
class Accion:
    """Acción legal a = (c, R): carta lanzada y tupla de cartas capturadas."""

    carta: Carta
    capturadas: Tuple[Carta, ...] = ()
    tipo_captura: str = "descarte"  # descarte | igualación | suma | *_escalera
    es_caida: bool = False
    es_limpia: bool = False

    def describir(self) -> str:
        if not self.capturadas:
            return f"Descartar {self.carta} en mesa"
        cap_txt = ", ".join(str(c) for c in self.capturadas)
        etiquetas = [self.tipo_captura.replace("_", " + ")]
        if self.es_caida:
            etiquetas.append("Caída +2")
        if self.es_limpia:
            etiquetas.append("Limpia +2")
        return f"Lanzar {self.carta} -> capturar [{cap_txt}] ({', '.join(etiquetas)})"


@dataclass(frozen=True)
class EstadoJuego:
    """Estado formal s = (H, M, j, L, V, P, C) del juego del 40.

    - manos: tupla de 4 tuplas (índices 0..3 corresponden a J1..J4).
    - mesa: tupla de cartas visibles sobre la mesa.
    - jugador_actual: entero en {1, 2, 3, 4}.
    - ultima_carta: última carta dejada/lanzada relevante para caída.
    - ultimo_jugador: jugador que lanzó ultima_carta (1..4 o None).
    - memoria: frozenset con las cartas ya vistas o jugadas en la mano.
    - puntos_max / puntos_min: puntos acumulados por caída y limpia.
    - carton_max / carton_min: cantidad de cartas capturadas por cada equipo.
    """

    manos: Tuple[Tuple[Carta, ...], Tuple[Carta, ...], Tuple[Carta, ...], Tuple[Carta, ...]]
    mesa: Tuple[Carta, ...]
    jugador_actual: int = 1
    ultima_carta: Optional[Carta] = None
    ultimo_jugador: Optional[int] = None
    memoria: frozenset[Carta] = field(default_factory=frozenset)
    puntos_max: int = 0
    puntos_min: int = 0
    carton_max: int = 0
    carton_min: int = 0

    def __post_init__(self) -> None:
        if len(self.manos) != 4:
            raise ValueError(
                f"manos debe contener exactamente 4 tuplas (J1..J4); se recibió {len(self.manos)}."
            )
        if self.jugador_actual not in (1, 2, 3, 4):
            raise ValueError(f"jugador_actual debe ser 1, 2, 3 o 4; se recibió {self.jugador_actual}.")
        if self.ultimo_jugador is not None and self.ultimo_jugador not in (1, 2, 3, 4):
            raise ValueError(f"ultimo_jugador inválido: {self.ultimo_jugador}.")
        todas_activas = list(itertools.chain.from_iterable(self.manos)) + list(self.mesa)
        if len(todas_activas) != len(set(todas_activas)):
            raise ValueError("EstadoJuego inválido: hay cartas duplicadas entre las manos y la mesa.")


@dataclass(frozen=True)
class PesosHeuristica:
    """Pesos de f_eval(s) = w1*P(s) + w2*C(s) - w3*R(s) + w4*S(s)."""

    w1_puntos: float = 2.0
    w2_carton: float = 0.5
    w3_riesgo_caida: float = 1.6
    w4_sinergia_mano: float = 0.7


@dataclass
class EstadisticasBusqueda:
    """Métricas registradas durante la exploración Minimax."""

    nodos_evaluados: int = 0
    nodos_hoja: int = 0
    nodos_terminales: int = 0
    profundidad_max_alcanzada: int = 0
    tiempo_segundos: float = 0.0


@dataclass(frozen=True)
class EvaluacionAccion:
    """Resultado individual de una acción candidata en la raíz."""

    accion: Accion
    valor: float
    nodos_evaluados: int
    tiempo_segundos: float
    justificacion: str


@dataclass(frozen=True)
class ResultadoMinimax:
    """Salida principal de decision_minimax()."""

    accion_recomendada: Optional[Accion]
    valor: float
    jugador: int
    profundidad_limite: Optional[int]
    nodos_evaluados: int
    nodos_hoja: int
    nodos_terminales: int
    tiempo_segundos: float
    ranking: Tuple[EvaluacionAccion, ...]
    profundidad_max_alcanzada: int = 0


# =============================================================================
# 2. UTILIDADES DE BARAJA Y PARSEO
# =============================================================================

def crear_baraja() -> List[Carta]:
    """Genera las 40 cartas únicas (10 valores x 4 palos)."""
    return [Carta(v, p) for v in VALORES for p in PALOS]


def siguiente_jugador(jugador: int) -> int:
    """Orden cíclico de turnos: (j mod 4) + 1."""
    return (jugador % 4) + 1


def es_jugador_max(jugador: int) -> bool:
    """Retorna True si el jugador pertenece al equipo MAX {J1, J3}."""
    return jugador in EQUIPO_MAX


def parsear_carta(texto: str, usadas: Optional[set[Carta]] = None) -> Carta:
    """Convierte texto como '7', 'KC', 'K♥' o 'A♠' en un objeto Carta válido.

    Si se omite el palo (ej. 'K' o '7'), asigna el primer palo libre respecto
    al conjunto `usadas`.
    """
    limpio = texto.strip().upper()
    if not limpio:
        raise ValueError("Texto de carta vacío.")

    usadas_ref = usadas if usadas is not None else set()

    if len(limpio) == 1:
        valor = limpio
        for palo in PALOS:
            candidata = Carta(valor, palo)
            if candidata not in usadas_ref:
                return candidata
        raise ValueError(f"Ya no quedan palos disponibles para el valor {valor!r}.")

    valor, sufijo = limpio[0], limpio[1:]
    if sufijo not in ALIAS_PALO:
        raise ValueError(
            f"Formato de carta inválido: {texto!r}. Ejemplos válidos: K, 7, AH, KC, 5P, 2D, 7T."
        )
    carta = Carta(valor, ALIAS_PALO[sufijo])
    if carta in usadas_ref:
        raise ValueError(f"La carta {carta} ya fue ingresada o vista en la mano.")
    return carta


def parsear_lista_cartas(texto: str, usadas: Optional[set[Carta]] = None) -> List[Carta]:
    """Parsea una lista separada por comas o espacios (ej. 'K, A, 5, 2, 7')."""
    if not texto.strip():
        return []
    tokens = [t.strip() for t in texto.replace(",", " ").split() if t.strip()]
    usadas_local = set(usadas) if usadas is not None else set()
    resultado: List[Carta] = []
    for tok in tokens:
        carta = parsear_carta(tok, usadas_local)
        resultado.append(carta)
        usadas_local.add(carta)
    return resultado


def dominio_disponible(
    mano_propia: Sequence[Carta],
    mesa: Sequence[Carta],
    memoria: Iterable[Carta],
) -> List[Carta]:
    """Reducción de dominio (Cap. 5): cartas aún no vistas en la baraja de 40."""
    conocidas = set(mano_propia) | set(mesa) | set(memoria)
    return [c for c in crear_baraja() if c not in conocidas]


def construir_manos_desde_dominio(
    mano_j1: Sequence[Carta],
    mesa: Sequence[Carta],
    memoria: Iterable[Carta],
    posicion_en_ronda: int = 1,
    semilla: int = 42,
) -> Tuple[Tuple[Carta, ...], Tuple[Carta, ...], Tuple[Carta, ...], Tuple[Carta, ...]]:
    """Asigna manos deterministas a J2, J3 y J4 a partir del dominio reducido.

    Se usa únicamente cuando el usuario no conoce las manos reales y desea
    ejecutar el baseline Minimax puro de forma reproducible.
    """
    n_j1 = len(mano_j1)
    if n_j1 == 0:
        return ((), (), (), ())

    pool = dominio_disponible(mano_j1, mesa, memoria)
    rng = random.Random(semilla)
    rng.shuffle(pool)

    # Si J1 va en posición p (1..4) de esta ronda, los jugadores 1..p-1 ya jugaron
    # en la ronda actual y tienen una carta menos (siempre que no se quede negativo).
    tamanos = [n_j1, n_j1, n_j1, n_j1]
    for paso in range(1, posicion_en_ronda):
        # Los jugadores anteriores a J1 en la ronda actual son J4, luego J3, luego J2.
        idx_previo = (4 - paso) % 4
        tamanos[idx_previo] = max(0, n_j1 - 1)

    manos: List[Tuple[Carta, ...]] = [tuple(mano_j1), (), (), ()]
    cursor = 0
    for idx in (1, 2, 3):
        cantidad = min(tamanos[idx], len(pool) - cursor)
        manos[idx] = tuple(pool[cursor : cursor + cantidad])
        cursor += cantidad
    return (manos[0], manos[1], manos[2], manos[3])


# =============================================================================
# 3. REGLAS DEL 40 (ADAPTADOR DE REFERENCIA COMPATIBLE CON src/reglas_40.py)
# =============================================================================

def _extender_escalera(
    orden_inicio: int,
    mesa_disponible: Sequence[Carta],
    ultima_carta: Optional[Carta],
) -> Tuple[Carta, ...]:
    """Devuelve la cadena ascendente máxima consecutiva desde orden_inicio."""
    candidatas: List[Carta] = []
    orden_actual = orden_inicio
    disponibles = list(mesa_disponible)

    while orden_actual <= 10:
        coincidencias = [c for c in disponibles if c.orden == orden_actual]
        if not coincidencias:
            break
        # Si alguna coincidencia es la última carta lanzada, se prioriza incluirla.
        elegida = next((c for c in coincidencias if c == ultima_carta), coincidencias[0])
        candidatas.append(elegida)
        disponibles.remove(elegida)
        orden_actual += 1

    return tuple(candidatas)


def _clave_deduplicacion(accion: Accion) -> Tuple[str, Tuple[str, ...], str, bool, bool]:
    """Evita duplicar acciones idénticas que solo difieren por palo en mesa."""
    valores_cap = tuple(sorted(c.valor for c in accion.capturadas))
    return (accion.carta.valor, valores_cap, accion.tipo_captura, accion.es_caida, accion.es_limpia)


def obtener_acciones_legales(estado: EstadoJuego) -> List[Accion]:
    """Calcula Acciones(s): todas las jugadas legales del jugador en turno.

    Reglas modeladas:
    - Igualación directa (mismo valor en mesa) + extensión opcional por escalera.
    - Captura por suma (exactamente 2 cartas numéricas A=1..7) + escalera.
    - Detección automática de Caída (+2, solo por igualación directa sobre la
      última carta lanzada por el equipo rival) y Limpia (+2).
    - Descarte cuando la carta elegida no tiene captura disponible en mesa.
    """
    mano = estado.manos[estado.jugador_actual - 1]
    mesa = estado.mesa
    ultima = estado.ultima_carta
    rival_previo = (
        estado.ultimo_jugador is not None
        and es_jugador_max(estado.jugador_actual) != es_jugador_max(estado.ultimo_jugador)
    )
    acciones: List[Accion] = []
    vistas_acciones: set[Tuple[str, Tuple[str, ...], str, bool, bool]] = set()
    valores_mano_vistos: set[str] = set()

    def registrar(accion: Accion) -> None:
        clave = _clave_deduplicacion(accion)
        if clave not in vistas_acciones:
            vistas_acciones.add(clave)
            acciones.append(accion)

    for carta in mano:
        # No necesitamos probar dos palos distintos del mismo valor en mano
        # porque el palo no afecta las capturas.
        if carta.valor in valores_mano_vistos:
            continue
        valores_mano_vistos.add(carta.valor)

        capturas_de_carta: List[Accion] = []

        # 1) Igualación directa (+ escalera)
        iguales = [c for c in mesa if c.valor == carta.valor]
        if iguales:
            base = next((c for c in iguales if c == ultima), iguales[0])
            resto_mesa = [c for c in mesa if c != base]
            escalera = _extender_escalera(carta.orden + 1, resto_mesa, ultima)
            capturadas = (base,) + escalera
            tipo = "igualación_escalera" if escalera else "igualación"
            # Caída solo por igualación directa de la última carta del equipo rival
            # (evita caída entre compañeros y caída incidental dentro de una escalera).
            es_caida = rival_previo and ultima is not None and base == ultima
            es_limpia = len(capturadas) == len(mesa)
            capturas_de_carta.append(
                Accion(carta, capturadas, tipo, es_caida=es_caida, es_limpia=es_limpia)
            )

        # 2) Captura por suma de 2 cartas numéricas (solo A..7) + escalera
        if carta.valor_suma is not None:
            numericas = [c for c in mesa if c.valor_suma is not None]
            pares_vistos: set[Tuple[str, str]] = set()
            for c1, c2 in itertools.combinations(numericas, 2):
                if c1.valor_suma + c2.valor_suma != carta.valor_suma:
                    continue
                clave_par = tuple(sorted((c1.valor, c2.valor)))
                if clave_par in pares_vistos:
                    continue
                pares_vistos.add(clave_par)
                # Preferir si alguno coincide con ultima_carta (si existiera duplicado)
                base_par = (c1, c2)
                if ultima is not None and ultima not in base_par:
                    for alt in numericas:
                        if alt == ultima and alt.valor == c1.valor:
                            base_par = (alt, c2)
                            break
                        if alt == ultima and alt.valor == c2.valor:
                            base_par = (c1, alt)
                            break
                resto_mesa = [c for c in mesa if c not in base_par]
                escalera = _extender_escalera(carta.orden + 1, resto_mesa, ultima)
                capturadas = base_par + escalera
                tipo = "suma_escalera" if escalera else "suma"
                # Criterio uniforme con igualación directa: la captura por suma
                # no cuenta como caída salvo que la variante del curso indique lo contrario.
                es_caida = False
                es_limpia = len(capturadas) == len(mesa)
                capturas_de_carta.append(
                    Accion(carta, capturadas, tipo, es_caida=es_caida, es_limpia=es_limpia)
                )

        if capturas_de_carta:
            for acc in capturas_de_carta:
                registrar(acc)
        else:
            registrar(Accion(carta=carta, capturadas=(), tipo_captura="descarte"))

    return acciones


def aplicar_accion(estado: EstadoJuego, accion: Accion) -> EstadoJuego:
    """Función de transición Resultado(s, a) -> s' sin mutar el estado original."""
    idx = estado.jugador_actual - 1
    mano_actual = list(estado.manos[idx])
    mano_actual.remove(accion.carta)

    nuevas_manos = list(estado.manos)
    nuevas_manos[idx] = tuple(mano_actual)

    nueva_memoria = estado.memoria | {accion.carta} | set(accion.capturadas)

    puntos_ganados = (2 if accion.es_caida else 0) + (2 if accion.es_limpia else 0)
    cartas_recogidas = (len(accion.capturadas) + 1) if accion.capturadas else 0

    puntos_max = estado.puntos_max
    puntos_min = estado.puntos_min
    carton_max = estado.carton_max
    carton_min = estado.carton_min

    if es_jugador_max(estado.jugador_actual):
        puntos_max += puntos_ganados
        carton_max += cartas_recogidas
    else:
        puntos_min += puntos_ganados
        carton_min += cartas_recogidas

    if accion.capturadas:
        capturadas_set = set(accion.capturadas)
        nueva_mesa = tuple(c for c in estado.mesa if c not in capturadas_set)
        # Tras una captura, la carta jugada ya no queda tendida para que le caigan.
        nueva_ultima = None
        nuevo_ultimo_jugador = None
    else:
        nueva_mesa = estado.mesa + (accion.carta,)
        nueva_ultima = accion.carta
        nuevo_ultimo_jugador = estado.jugador_actual

    return EstadoJuego(
        manos=(nuevas_manos[0], nuevas_manos[1], nuevas_manos[2], nuevas_manos[3]),
        mesa=nueva_mesa,
        jugador_actual=siguiente_jugador(estado.jugador_actual),
        ultima_carta=nueva_ultima,
        ultimo_jugador=nuevo_ultimo_jugador,
        memoria=nueva_memoria,
        puntos_max=puntos_max,
        puntos_min=puntos_min,
        carton_max=carton_max,
        carton_min=carton_min,
    )


def es_terminal(estado: EstadoJuego) -> bool:
    """Terminal(s): verdadero cuando los 4 jugadores se quedan sin cartas."""
    return all(len(m) == 0 for m in estado.manos)


def _siguiente_jugador_con_cartas(estado: EstadoJuego) -> Optional[int]:
    """Devuelve el próximo jugador (incluyendo el actual) con al menos 1 carta."""
    jugador = estado.jugador_actual
    for _ in range(4):
        if estado.manos[jugador - 1]:
            return jugador
        jugador = siguiente_jugador(jugador)
    return None


def _calcular_sinergia_mano(mano: Sequence[Carta]) -> float:
    """Mide potencial táctico interno de una mano (sumas, escaleras y pares)."""
    if not mano:
        return 0.0

    sinergia = 0.0
    valores = [c.valor for c in mano]
    ordenes = sorted({c.orden for c in mano})
    numericas = [c.valor_suma for c in mano if c.valor_suma is not None]
    set_numericas = set(numericas)

    # 1) Potencial de suma: par (a, b) cuya suma coincide con otra carta numérica en mano.
    for i in range(len(numericas)):
        for j in range(i + 1, len(numericas)):
            suma = numericas[i] + numericas[j]
            if suma <= 7 and suma in set_numericas:
                sinergia += 1.0

    # 2) Potencial de escalera: cartas consecutivas en mano.
    for i in range(len(ordenes) - 1):
        if ordenes[i + 1] == ordenes[i] + 1:
            sinergia += 0.45

    # 3) Pares internos (permiten cubrirse o buscar caída si cae esa carta).
    for v in set(valores):
        conteo = valores.count(v)
        if conteo >= 2:
            sinergia += 0.55 * (conteo - 1)

    return sinergia


def _calcular_riesgo_caida(estado: EstadoJuego) -> float:
    """R(s): riesgo de caída para MAX (positivo perjudica a MAX, negativo favorece a MAX).

    Evalúa si `ultima_carta` permanece expuesta frente al próximo jugador rival
    con cartas (ignorando manos vacías y evitando caída entre compañeros), y qué
    proporción de copias del mismo valor no han sido vistas en memoria ni en mesa.
    """
    if estado.ultima_carta is None or estado.ultimo_jugador is None:
        return 0.0

    proximo = _siguiente_jugador_con_cartas(estado)
    if proximo is None or es_jugador_max(proximo) == es_jugador_max(estado.ultimo_jugador):
        return 0.0

    objetivo = estado.ultima_carta.valor
    vistas = set(estado.memoria) | set(estado.mesa)
    vistas_mismo_valor = sum(1 for c in vistas if c.valor == objetivo)
    copias_ocultas = max(0, 4 - vistas_mismo_valor)
    mano_siguiente = estado.manos[proximo - 1]

    # En escenario determinista conocemos la mano del siguiente jugador activo:
    # combinamos amenaza directa (si la tiene) con exposición general del valor.
    if any(c.valor == objetivo for c in mano_siguiente):
        magnitud = 1.0
    else:
        magnitud = min(0.25, 0.25 * (copias_ocultas / 3.0))

    if es_jugador_max(estado.ultimo_jugador):
        return +magnitud  # MAX dejó carta expuesta -> riesgo para MAX.
    return -magnitud      # MIN dejó carta expuesta -> oportunidad para MAX.


def evaluar_utilidad(estado: EstadoJuego, pesos: Optional[PesosHeuristica] = None) -> float:
    """Utilidad(s) en estados terminales desde la perspectiva del equipo MAX."""
    p = pesos or PesosHeuristica()
    diff_puntos = estado.puntos_max - estado.puntos_min
    diff_carton = estado.carton_max - estado.carton_min
    return p.w1_puntos * diff_puntos + p.w2_carton * diff_carton


def evaluar_heuristica(estado: EstadoJuego, pesos: Optional[PesosHeuristica] = None) -> float:
    """f_eval(s) = w1*P(s) + w2*C(s) - w3*R(s) + w4*S(s)."""
    p = pesos or PesosHeuristica()
    puntos = estado.puntos_max - estado.puntos_min
    carton = estado.carton_max - estado.carton_min
    riesgo = _calcular_riesgo_caida(estado)

    sinergia_max = _calcular_sinergia_mano(estado.manos[0]) + _calcular_sinergia_mano(estado.manos[2])
    sinergia_min = _calcular_sinergia_mano(estado.manos[1]) + _calcular_sinergia_mano(estado.manos[3])
    sinergia = sinergia_max - sinergia_min

    return (
        p.w1_puntos * puntos
        + p.w2_carton * carton
        - p.w3_riesgo_caida * riesgo
        + p.w4_sinergia_mano * sinergia
    )


def _construir_justificacion(
    estado: EstadoJuego,
    accion: Accion,
    valor: float,
    estado_siguiente: EstadoJuego,
) -> str:
    """Explica de forma legible los factores que sostienen el valor obtenido."""
    partes: List[str] = []

    if accion.es_caida:
        partes.append("logra Caída (+2 pts)")
    if accion.es_limpia:
        partes.append("logra Limpia (+2 pts)")

    if accion.capturadas:
        total_carton = len(accion.capturadas) + 1
        tipo_legible = accion.tipo_captura.replace("_", " + ")
        partes.append(f"captura por {tipo_legible} (+{total_carton} cartas de cartón)")
    else:
        partes.append("no captura en este turno")

    # Cambio de sinergia de la propia mano tras lanzar la carta.
    mano_antes = estado.manos[estado.jugador_actual - 1]
    mano_despues = estado_siguiente.manos[estado.jugador_actual - 1]
    delta_sinergia = _calcular_sinergia_mano(mano_despues) - _calcular_sinergia_mano(mano_antes)
    if delta_sinergia <= -0.8:
        partes.append("rompe sinergia interna de la mano (ej. suma/escalera)")
    elif delta_sinergia >= -0.05 and not accion.capturadas:
        partes.append("conserva sinergias internas de la mano")

    # Riesgo inmediato si dejó carta expuesta al próximo rival con cartas.
    if not accion.capturadas:
        riesgo = _calcular_riesgo_caida(estado_siguiente)
        if (es_jugador_max(estado.jugador_actual) and riesgo >= 0.9) or (
            not es_jugador_max(estado.jugador_actual) and riesgo <= -0.9
        ):
            partes.append("expone la carta a posible caída inmediata del rival")

    detalle = "; ".join(partes)
    return f"{detalle} (valor árbol: {valor:+.2f})."


# =============================================================================
# 4. MOTOR MINIMAX PURO (INTEGRANTE 3)
# =============================================================================

def _evaluar_nodo_corte(
    estado: EstadoJuego,
    profundidad_actual: int,
    profundidad_limite: Optional[int],
    pesos: PesosHeuristica,
    stats: EstadisticasBusqueda,
) -> Optional[float]:
    """Gestiona conteo de nodos y casos base (estado terminal o límite de profundidad)."""
    if es_terminal(estado):
        stats.nodos_evaluados += 1
        stats.nodos_terminales += 1
        stats.nodos_hoja += 1
        if profundidad_actual > stats.profundidad_max_alcanzada:
            stats.profundidad_max_alcanzada = profundidad_actual
        return evaluar_utilidad(estado, pesos)

    # Si el jugador en turno no tiene cartas pero otros sí, se salta sin contar nodo fantasma.
    if not estado.manos[estado.jugador_actual - 1]:
        return None

    stats.nodos_evaluados += 1
    if profundidad_actual > stats.profundidad_max_alcanzada:
        stats.profundidad_max_alcanzada = profundidad_actual

    if profundidad_limite is not None and profundidad_actual >= profundidad_limite:
        stats.nodos_hoja += 1
        return evaluar_heuristica(estado, pesos)

    return None


def _avanzar_turno_vacio(estado: EstadoJuego) -> EstadoJuego:
    """Pasa el turno si el jugador actual ya agotó sus cartas antes de terminar la mano."""
    return EstadoJuego(
        manos=estado.manos,
        mesa=estado.mesa,
        jugador_actual=siguiente_jugador(estado.jugador_actual),
        ultima_carta=estado.ultima_carta,
        ultimo_jugador=estado.ultimo_jugador,
        memoria=estado.memoria,
        puntos_max=estado.puntos_max,
        puntos_min=estado.puntos_min,
        carton_max=estado.carton_max,
        carton_min=estado.carton_min,
    )


def valor_max(
    estado: EstadoJuego,
    profundidad_actual: int = 0,
    profundidad_limite: Optional[int] = 4,
    pesos: Optional[PesosHeuristica] = None,
    stats: Optional[EstadisticasBusqueda] = None,
) -> float:
    """Función MAX de Minimax puro (corresponde a J1 y J3)."""
    if not es_jugador_max(estado.jugador_actual):
        raise ValueError(
            f"valor_max() requiere un jugador del equipo MAX {sorted(EQUIPO_MAX)}; "
            f"se recibió J{estado.jugador_actual}."
        )

    p = pesos or PesosHeuristica()
    st = stats if stats is not None else EstadisticasBusqueda()

    valor_base = _evaluar_nodo_corte(estado, profundidad_actual, profundidad_limite, p, st)
    if valor_base is not None:
        return valor_base

    if not estado.manos[estado.jugador_actual - 1]:
        siguiente = _avanzar_turno_vacio(estado)
        if es_jugador_max(siguiente.jugador_actual):
            return valor_max(siguiente, profundidad_actual, profundidad_limite, p, st)
        return valor_min(siguiente, profundidad_actual, profundidad_limite, p, st)

    mejor_valor = -math.inf
    for accion in obtener_acciones_legales(estado):
        siguiente = aplicar_accion(estado, accion)
        if es_jugador_max(siguiente.jugador_actual):
            v = valor_max(siguiente, profundidad_actual + 1, profundidad_limite, p, st)
        else:
            v = valor_min(siguiente, profundidad_actual + 1, profundidad_limite, p, st)
        if v > mejor_valor:
            mejor_valor = v
    return mejor_valor


def valor_min(
    estado: EstadoJuego,
    profundidad_actual: int = 0,
    profundidad_limite: Optional[int] = 4,
    pesos: Optional[PesosHeuristica] = None,
    stats: Optional[EstadisticasBusqueda] = None,
) -> float:
    """Función MIN de Minimax puro (corresponde a J2 y J4)."""
    if es_jugador_max(estado.jugador_actual):
        raise ValueError(
            f"valor_min() requiere un jugador del equipo MIN {sorted(EQUIPO_MIN)}; "
            f"se recibió J{estado.jugador_actual}."
        )

    p = pesos or PesosHeuristica()
    st = stats if stats is not None else EstadisticasBusqueda()

    valor_base = _evaluar_nodo_corte(estado, profundidad_actual, profundidad_limite, p, st)
    if valor_base is not None:
        return valor_base

    if not estado.manos[estado.jugador_actual - 1]:
        siguiente = _avanzar_turno_vacio(estado)
        if es_jugador_max(siguiente.jugador_actual):
            return valor_max(siguiente, profundidad_actual, profundidad_limite, p, st)
        return valor_min(siguiente, profundidad_actual, profundidad_limite, p, st)

    mejor_valor = math.inf
    for accion in obtener_acciones_legales(estado):
        siguiente = aplicar_accion(estado, accion)
        if es_jugador_max(siguiente.jugador_actual):
            v = valor_max(siguiente, profundidad_actual + 1, profundidad_limite, p, st)
        else:
            v = valor_min(siguiente, profundidad_actual + 1, profundidad_limite, p, st)
        if v < mejor_valor:
            mejor_valor = v
    return mejor_valor


def decision_minimax(
    estado: EstadoJuego,
    profundidad_limite: Optional[int] = 4,
    pesos: Optional[PesosHeuristica] = None,
) -> ResultadoMinimax:
    """Ejecuta Minimax puro desde la raíz y devuelve ranking, métricas y mejor acción.

    Args:
        estado: EstadoJuego actual (manos conocidas/fijadas).
        profundidad_limite: Número máximo de niveles (plies) a explorar desde la raíz
            (0 evalúa solo la raíz). Por defecto 4 (una ronda completa de 4 turnos).
            Use None para llegar siempre al cierre de la mano.
        pesos: Pesos de la función heurística f_eval(s).
    """
    if profundidad_limite is not None and profundidad_limite < 0:
        raise ValueError("profundidad_limite no puede ser negativa.")

    p = pesos or PesosHeuristica()
    stats = EstadisticasBusqueda()
    t_inicio = time.perf_counter()

    # Contamos la raíz del árbol de decisión.
    stats.nodos_evaluados += 1

    if es_terminal(estado) or not estado.manos[estado.jugador_actual - 1]:
        stats.nodos_terminales += 1
        stats.nodos_hoja += 1
        stats.tiempo_segundos = time.perf_counter() - t_inicio
        return ResultadoMinimax(
            accion_recomendada=None,
            valor=evaluar_utilidad(estado, p),
            jugador=estado.jugador_actual,
            profundidad_limite=profundidad_limite,
            nodos_evaluados=stats.nodos_evaluados,
            nodos_hoja=stats.nodos_hoja,
            nodos_terminales=stats.nodos_terminales,
            tiempo_segundos=stats.tiempo_segundos,
            ranking=(),
            profundidad_max_alcanzada=0,
        )

    if profundidad_limite == 0:
        stats.nodos_hoja += 1
        stats.tiempo_segundos = time.perf_counter() - t_inicio
        return ResultadoMinimax(
            accion_recomendada=None,
            valor=evaluar_heuristica(estado, p),
            jugador=estado.jugador_actual,
            profundidad_limite=0,
            nodos_evaluados=stats.nodos_evaluados,
            nodos_hoja=stats.nodos_hoja,
            nodos_terminales=stats.nodos_terminales,
            tiempo_segundos=stats.tiempo_segundos,
            ranking=(),
            profundidad_max_alcanzada=0,
        )

    es_max = es_jugador_max(estado.jugador_actual)
    acciones = obtener_acciones_legales(estado)
    evaluaciones: List[EvaluacionAccion] = []

    for accion in acciones:
        sub_stats = EstadisticasBusqueda()
        t_rama = time.perf_counter()
        siguiente = aplicar_accion(estado, accion)

        if es_jugador_max(siguiente.jugador_actual):
            valor_accion = valor_max(siguiente, 1, profundidad_limite, p, sub_stats)
        else:
            valor_accion = valor_min(siguiente, 1, profundidad_limite, p, sub_stats)

        t_rama_fin = time.perf_counter() - t_rama

        stats.nodos_evaluados += sub_stats.nodos_evaluados
        stats.nodos_hoja += sub_stats.nodos_hoja
        stats.nodos_terminales += sub_stats.nodos_terminales
        stats.profundidad_max_alcanzada = max(
            stats.profundidad_max_alcanzada, sub_stats.profundidad_max_alcanzada
        )

        justificacion = _construir_justificacion(estado, accion, valor_accion, siguiente)
        evaluaciones.append(
            EvaluacionAccion(
                accion=accion,
                valor=valor_accion,
                nodos_evaluados=sub_stats.nodos_evaluados,
                tiempo_segundos=t_rama_fin,
                justificacion=justificacion,
            )
        )

    evaluaciones.sort(key=lambda e: e.valor, reverse=es_max)
    stats.tiempo_segundos = time.perf_counter() - t_inicio

    mejor = evaluaciones[0]
    return ResultadoMinimax(
        accion_recomendada=mejor.accion,
        valor=mejor.valor,
        jugador=estado.jugador_actual,
        profundidad_limite=profundidad_limite,
        nodos_evaluados=stats.nodos_evaluados,
        nodos_hoja=stats.nodos_hoja,
        nodos_terminales=stats.nodos_terminales,
        tiempo_segundos=stats.tiempo_segundos,
        ranking=tuple(evaluaciones),
        profundidad_max_alcanzada=stats.profundidad_max_alcanzada,
    )
