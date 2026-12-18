from __future__ import annotations

import argparse
import sys
from typing import List, Optional, Set, Tuple

from src.minmax import (
    Carta,
    EstadoJuego,
    PesosHeuristica,
    ResultadoMinimax,
    aplicar_accion,
    construir_manos_desde_dominio,
    decision_minimax,
    dominio_disponible,
    parsear_carta,
    parsear_lista_cartas,
)


def _formatear_cartas(cartas: Tuple[Carta, ...] | List[Carta]) -> str:
    if not cartas:
        return "[]"
    return "[" + ", ".join(str(c) for c in cartas) + "]"


def imprimir_resultado(resultado: ResultadoMinimax, titulo: str = "RANKING MINIMAX PURO") -> None:
    print("\n" + "=" * 78)
    print(f" {titulo}")
    print("=" * 78)

    if not resultado.ranking:
        print(" No hay jugadas legales disponibles (estado terminal o mano vacía).")
        print(f" Utilidad final: {resultado.valor:+.2f}")
        return

    print(
        f" Jugador en turno: J{resultado.jugador} | "
        f"Profundidad máx.: {resultado.profundidad_limite if resultado.profundidad_limite is not None else 'Cierre de mano'}"
    )
    print("-" * 78)
    print(f" {'#':<3} {'Valor':>8} {'Nodos':>8} {'Tiempo(ms)':>11}  Acción")
    print("-" * 78)

    for idx, ev in enumerate(resultado.ranking, start=1):
        print(
            f" {idx:<3} {ev.valor:>+8.2f} {ev.nodos_evaluados:>8} "
            f"{ev.tiempo_segundos * 1000:>10.2f}  {ev.accion.describir()}"
        )
        print(f"     -> {ev.justificacion}")

    print("-" * 78)
    assert resultado.accion_recomendada is not None
    print(f" RECOMENDACIÓN: {resultado.accion_recomendada.describir()}")
    print(
        f" MÉTRICAS TOTALES -> Nodos evaluados: {resultado.nodos_evaluados} | "
        f"Hojas: {resultado.nodos_hoja} (terminales: {resultado.nodos_terminales}) | "
        f"Tiempo: {resultado.tiempo_segundos * 1000:.2f} ms"
    )
    print("=" * 78)


def _pedir_cartas(mensaje: str, usadas: Set[Carta], permitir_vacio: bool = False) -> List[Carta]:
    while True:
        crudo = input(mensaje).strip()
        if not crudo and permitir_vacio:
            return []
        try:
            cartas = parsear_lista_cartas(crudo, usadas)
            if not cartas and not permitir_vacio:
                print("  [!] Debes ingresar al menos una carta.")
                continue
            return cartas
        except ValueError as err:
            print(f"  [!] Error: {err}")


def _pedir_entero(mensaje: str, minimo: int, maximo: int, defecto: Optional[int] = None) -> int:
    while True:
        crudo = input(mensaje).strip()
        if not crudo and defecto is not None:
            return defecto
        try:
            valor = int(crudo)
            if minimo <= valor <= maximo:
                return valor
            print(f"  [!] Ingresa un número entre {minimo} y {maximo}.")
        except ValueError:
            print("  [!] Ingresa un número entero válido.")


def _pedir_ultima_carta(mesa: List[Carta]) -> Optional[Carta]:
    if not mesa:
        return None
    print(f" Cartas en mesa: {_formatear_cartas(mesa)}")
    while True:
        crudo = input(
            " Última carta lanzada por el jugador anterior (Enter si no aplica/ninguna): "
        ).strip()
        if not crudo:
            return None
        try:

            norm = crudo.upper()
            for c in reversed(mesa):
                if str(c).upper() == norm or c.valor == norm:
                    return c

            candidata = parsear_carta(norm)
            if candidata in mesa:
                return candidata
            print("  [!] Esa carta no está en la mesa actual.")
        except ValueError as err:
            print(f"  [!] {err}")


def ejecutar_flujo_secuencial() -> None:
    print("\n--- ASISTENTE SECUENCIAL DEL 40 (5 -> 1 carta) ---")
    print("Puedes escribir solo valores (K, A, 5, 2, 7) o valor+palo (KC, AH, 5P, 2D, 7T).")
    print("Nota: J1 (tú) y J3 pertenecen a MAX; J2 y J4 pertenecen a MIN.")

    modo_manos = _pedir_entero(
        "\nEscenario para Minimax puro:\n"
        "  1) Manos ajenas generadas desde dominio reducido (semilla fija reproducible)\n"
        "  2) Ingresar manualmente las manos conocidas de J2, J3 y J4\n"
        "Elige opción [1]: ",
        1,
        2,
        defecto=1,
    )
    profundidad_raw = input("Profundidad máxima de búsqueda (Enter=4, 'T'=hasta cierre): ").strip().upper()
    if profundidad_raw == "T":
        profundidad: Optional[int] = None
    elif profundidad_raw == "":
        profundidad = 4
    else:
        try:
            profundidad = max(0, int(profundidad_raw))
        except ValueError:
            print("  [!] Valor inválido; se usa profundidad 4.")
            profundidad = 4

    semilla = 42
    if modo_manos == 1:
        semilla = _pedir_entero("Semilla fija para reproducibilidad [42]: ", 0, 999999, defecto=42)

    memoria_global: Set[Carta] = set()
    puntos_max = 0
    puntos_min = 0
    carton_max = 0
    carton_min = 0
    pesos = PesosHeuristica()

    mano_j1: List[Carta] = []
    turno_num = 1

    while True:
        print(f"\n{'#' * 60}")
        print(f" TURNO {turno_num} DE LA MANO")
        print(f"{'#' * 60}")

        if turno_num == 1:
            mano_j1 = _pedir_cartas("1. Tu mano actual (ej. K, A, 5, 2, 7): ", set())
        else:
            print(f"1. Tu mano restante actual: {_formatear_cartas(mano_j1)}")
            if input("   ¿Deseas editar tu mano manualmente? (s/N): ").strip().lower() == "s":
                mano_j1 = _pedir_cartas("   Nueva mano actual: ", set())

        if not mano_j1:
            print("Mano finalizada. ¡No quedan cartas!")
            break

        usadas_para_mesa = set(mano_j1)
        posicion = _pedir_entero("2. Tu posición en la ronda (1, 2, 3 o 4) [1]: ", 1, 4, defecto=1)

        if posicion == 1:
            mesa = _pedir_cartas(
                "3. Cartas visibles en mesa (Enter si está vacía []): ",
                usadas_para_mesa,
                permitir_vacio=True,
            )
        else:
            mesa = _pedir_cartas(
                "3. Cartas visibles en mesa (ej. 7, 4): ",
                usadas_para_mesa,
                permitir_vacio=True,
            )

        ultima = _pedir_ultima_carta(mesa) if mesa else None
        ultimo_jugador = 4 if ultima is not None else None

        print(f"5. Memoria acumulada hasta ahora ({len(memoria_global)}): {_formatear_cartas(sorted(memoria_global, key=lambda c: (c.orden, c.palo)))}")
        nuevas_vistas = _pedir_cartas(
            "   Agregar cartas adicionales ya vistas/levantadas (Enter si ninguna): ",
            usadas_para_mesa | set(mesa) | memoria_global,
            permitir_vacio=True,
        )
        memoria_actual = memoria_global | set(mesa) | set(nuevas_vistas)


        restantes = dominio_disponible(mano_j1, mesa, memoria_actual)
        print(
            f"   [Dominio reducido] Cartas conocidas: {len(set(mano_j1) | set(mesa) | memoria_actual)}/40 | "
            f"Cartas disponibles fuera de vista: {len(restantes)}"
        )

        if modo_manos == 2:
            ocupadas = set(mano_j1) | set(mesa) | memoria_actual
            m2 = _pedir_cartas("   Mano conocida de J2 (MIN): ", ocupadas, permitir_vacio=True)
            ocupadas |= set(m2)
            m3 = _pedir_cartas("   Mano conocida de J3 (MAX compañero): ", ocupadas, permitir_vacio=True)
            ocupadas |= set(m3)
            m4 = _pedir_cartas("   Mano conocida de J4 (MIN): ", ocupadas, permitir_vacio=True)
            manos = (tuple(mano_j1), tuple(m2), tuple(m3), tuple(m4))
        else:
            manos = construir_manos_desde_dominio(
                mano_j1=mano_j1,
                mesa=mesa,
                memoria=memoria_actual,
                posicion_en_ronda=posicion,
                semilla=semilla + turno_num,
            )
            print(
                f"   [Aviso] Minimax puro requiere manos deterministas. "
                f"Se fijaron manos compatibles con semilla={semilla + turno_num}:"
            )
            print(f"     J2(MIN): {_formatear_cartas(manos[1])} | J3(MAX): {_formatear_cartas(manos[2])} | J4(MIN): {_formatear_cartas(manos[3])}")

        estado = EstadoJuego(
            manos=manos,
            mesa=tuple(mesa),
            jugador_actual=1,
            ultima_carta=ultima,
            ultimo_jugador=ultimo_jugador,
            memoria=frozenset(memoria_actual),
            puntos_max=puntos_max,
            puntos_min=puntos_min,
            carton_max=carton_max,
            carton_min=carton_min,
        )

        resultado = decision_minimax(estado, profundidad_limite=profundidad, pesos=pesos)
        imprimir_resultado(resultado, f"RECOMENDACIÓN TURNO {turno_num} ({len(mano_j1)} cartas en mano)")

        if len(mano_j1) == 1:
            print("\nSe evaluó la última carta de la mano. Fin de la secuencia 5 -> 1.")
            break

        seguir = input("\n¿Continuar al siguiente turno con la carta jugada? (S/n): ").strip().lower()
        if seguir == "n":
            break

        assert resultado.accion_recomendada is not None
        print(f"   Enter para aceptar la recomendada ({resultado.accion_recomendada.carta}), o escribe la carta que realmente lanzaste.")
        elegida_raw = input("   Carta jugada realmente: ").strip().upper()
        if not elegida_raw:
            accion_real = resultado.accion_recomendada
        else:
            encontrada = next(
                (ev.accion for ev in resultado.ranking if str(ev.accion.carta).upper() == elegida_raw or ev.accion.carta.valor == elegida_raw),
                None,
            )
            if encontrada is None:
                print("   [!] Carta no encontrada en tu mano; se aplica la recomendada.")
                accion_real = resultado.accion_recomendada
            else:
                accion_real = encontrada

        estado_tras = aplicar_accion(estado, accion_real)
        mano_j1 = list(estado_tras.manos[0])
        memoria_global = set(estado_tras.memoria)
        puntos_max = estado_tras.puntos_max
        puntos_min = estado_tras.puntos_min
        carton_max = estado_tras.carton_max
        carton_min = estado_tras.carton_min
        turno_num += 1


def ejecutar_demo() -> None:
    pesos = PesosHeuristica()
    mano_j1 = parsear_lista_cartas("K, A, 5, 2, 7")


    ocupadas1 = set(mano_j1)
    m2 = parsear_lista_cartas("3, 4, 6, J, Q", ocupadas1)
    ocupadas1 |= set(m2)
    m3 = parsear_lista_cartas("3, 4, 6, J, Q", ocupadas1)
    ocupadas1 |= set(m3)
    m4 = parsear_lista_cartas("3, 4, 6, J, Q", ocupadas1)
    estado1 = EstadoJuego(
        manos=(tuple(mano_j1), tuple(m2), tuple(m3), tuple(m4)),
        mesa=(),
        jugador_actual=1,
        memoria=frozenset(),
    )
    res1 = decision_minimax(estado1, profundidad_limite=4, pesos=pesos)
    imprimir_resultado(res1, "DEMO 1: Saliendo 1.° en mesa vacía [] con [K, A, 5, 2, 7]")


    mano_j1_2 = parsear_lista_cartas("K, A, 5, 2, 7")
    mesa2 = parsear_lista_cartas("7, 4", set(mano_j1_2))
    ocupadas2 = set(mano_j1_2) | set(mesa2)
    m2_2 = parsear_lista_cartas("3, 6, J, Q", ocupadas2)
    ocupadas2 |= set(m2_2)
    m3_2 = parsear_lista_cartas("3, 6, J, Q, 2", ocupadas2)
    ocupadas2 |= set(m3_2)
    m4_2 = parsear_lista_cartas("3, 6, J, Q", ocupadas2)
    estado2 = EstadoJuego(
        manos=(tuple(mano_j1_2), tuple(m2_2), tuple(m3_2), tuple(m4_2)),
        mesa=tuple(mesa2),
        jugador_actual=1,
        ultima_carta=mesa2[0],
        ultimo_jugador=4,
        memoria=frozenset(mesa2),
    )
    res2 = decision_minimax(estado2, profundidad_limite=4, pesos=pesos)
    imprimir_resultado(res2, "DEMO 2: Con mesa [7, 4] (última carta rival: 7 -> Caída posible)")


    mano_j1_3 = parsear_lista_cartas("K, A, 7")
    mesa3 = parsear_lista_cartas("2, 5", set(mano_j1_3))
    ocupadas3 = set(mano_j1_3) | set(mesa3)
    m2_3 = parsear_lista_cartas("3, 4, J", ocupadas3)
    ocupadas3 |= set(m2_3)
    m3_3 = parsear_lista_cartas("3, 4, Q", ocupadas3)
    ocupadas3 |= set(m3_3)
    m4_3 = parsear_lista_cartas("6, 4, J", ocupadas3)
    estado3 = EstadoJuego(
        manos=(tuple(mano_j1_3), tuple(m2_3), tuple(m3_3), tuple(m4_3)),
        mesa=tuple(mesa3),
        jugador_actual=1,
        ultima_carta=mesa3[1],
        ultimo_jugador=4,
        memoria=frozenset(mesa3),
    )
    res3 = decision_minimax(estado3, profundidad_limite=4, pesos=pesos)
    imprimir_resultado(res3, "DEMO 3: Mesa [2, 5] con mano [K, A, 7] (Suma 2+5=7 y Limpia +2)")


def _configurar_consola_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    _configurar_consola_utf8()
    parser = argparse.ArgumentParser(description="Asistente Táctico Secuencial del 40 — Minimax Puro")
    parser.add_argument("--demo", action="store_true", help="Ejecuta escenarios de demostración y sale.")
    args = parser.parse_args()

    if args.demo:
        ejecutar_demo()
        return

    while True:
        print("\n=== ASISTENTE TÁCTICO SECUENCIAL DEL 40 (MINIMAX PURO) ===")
        print("1. Iniciar asistente secuencial en consola (5 -> 1 carta)")
        print("2. Ejecutar demostración rápida ([K, A, 5, 2, 7])")
        print("3. Salir")
        opcion = input("Selecciona una opción: ").strip()

        if opcion == "1":
            ejecutar_flujo_secuencial()
        elif opcion == "2":
            ejecutar_demo()
        elif opcion == "3":
            print("¡Éxitos en la partida y la defensa!")
            break
        else:
            print("Opción inválida. Ingresa 1, 2 o 3.")


if __name__ == "__main__":
    main()
