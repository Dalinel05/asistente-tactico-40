from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.minmax import (
    Carta,
    EstadoJuego,
    EstadisticasBusqueda,
    PesosHeuristica,
    aplicar_accion,
    crear_baraja,
    decision_minimax,
    dominio_disponible,
    es_jugador_max,
    es_terminal,
    evaluar_utilidad,
    obtener_acciones_legales,
    parsear_lista_cartas,
    siguiente_jugador,
    valor_max,
    valor_min,
)


class TestReglasYModelo(unittest.TestCase):
    def test_baraja_tiene_40_cartas_unicas(self) -> None:
        baraja = crear_baraja()
        self.assertEqual(len(baraja), 40)
        self.assertEqual(len(set(baraja)), 40)

    def test_equipos_y_turnos_ciclicos(self) -> None:
        self.assertTrue(es_jugador_max(1))
        self.assertFalse(es_jugador_max(2))
        self.assertTrue(es_jugador_max(3))
        self.assertFalse(es_jugador_max(4))
        self.assertEqual([siguiente_jugador(j) for j in (1, 2, 3, 4)], [2, 3, 4, 1])

    def test_no_captura_j_por_suma_de_5_y_3(self) -> None:
        j = Carta("J", "♥")
        c5 = Carta("5", "♦")
        c3 = Carta("3", "♣")
        estado = EstadoJuego(
            manos=((j,), (), (), ()),
            mesa=(c5, c3),
            jugador_actual=1,
        )
        acciones = obtener_acciones_legales(estado)
        self.assertEqual(len(acciones), 1)
        self.assertEqual(acciones[0].tipo_captura, "descarte")
        self.assertEqual(acciones[0].capturadas, ())

    def test_captura_por_suma_y_limpia(self) -> None:
        c7 = Carta("7", "♥")
        c2 = Carta("2", "♦")
        c5 = Carta("5", "♣")
        estado = EstadoJuego(
            manos=((c7,), (), (), ()),
            mesa=(c2, c5),
            jugador_actual=1,
        )
        acciones = obtener_acciones_legales(estado)
        self.assertEqual(len(acciones), 1)
        acc = acciones[0]
        self.assertEqual(acc.tipo_captura, "suma")
        self.assertTrue(acc.es_limpia)
        self.assertFalse(acc.es_caida)
        nuevo = aplicar_accion(estado, acc)
        self.assertEqual(nuevo.mesa, ())
        self.assertEqual(nuevo.puntos_max, 2)
        self.assertEqual(nuevo.carton_max, 3)

        self.assertEqual(len(estado.mesa), 2)
        self.assertEqual(len(estado.manos[0]), 1)

    def test_captura_igualacion_escalera_y_caida(self) -> None:
        c5_j = Carta("5", "♥")
        c5_m = Carta("5", "♣")
        c6_m = Carta("6", "♦")
        c7_m = Carta("7", "♠")
        estado = EstadoJuego(
            manos=((c5_j,), (), (), ()),
            mesa=(c5_m, c6_m, c7_m),
            jugador_actual=1,
            ultima_carta=c5_m,
            ultimo_jugador=4,
        )
        acciones = obtener_acciones_legales(estado)
        self.assertEqual(len(acciones), 1)
        acc = acciones[0]
        self.assertEqual(acc.tipo_captura, "igualación_escalera")
        self.assertTrue(acc.es_caida)
        self.assertTrue(acc.es_limpia)
        nuevo = aplicar_accion(estado, acc)
        self.assertEqual(nuevo.puntos_max, 4)
        self.assertEqual(nuevo.carton_max, 4)

    def test_reduccion_de_dominio(self) -> None:
        mano = parsear_lista_cartas("K, A, 5, 2, 7")
        mesa = parsear_lista_cartas("7, 4", set(mano))
        memoria = parsear_lista_cartas("Q, J", set(mano) | set(mesa))
        restantes = dominio_disponible(mano, mesa, memoria)
        self.assertEqual(len(restantes), 40 - 5 - 2 - 2)


class TestMotorMinimax(unittest.TestCase):
    def test_valor_max_y_valor_min_en_estado_terminal(self) -> None:
        estado = EstadoJuego(
            manos=((), (), (), ()),
            mesa=(),
            jugador_actual=1,
            puntos_max=4,
            puntos_min=2,
            carton_max=6,
            carton_min=2,
        )
        self.assertTrue(es_terminal(estado))
        esperado = evaluar_utilidad(estado, PesosHeuristica())

        self.assertAlmostEqual(esperado, 6.0)
        st_max = EstadisticasBusqueda()
        st_min = EstadisticasBusqueda()
        self.assertAlmostEqual(valor_max(estado, 0, 4, PesosHeuristica(), st_max), 6.0)
        self.assertAlmostEqual(valor_min(estado, 0, 4, PesosHeuristica(), st_min), 6.0)
        self.assertEqual(st_max.nodos_evaluados, 1)
        self.assertEqual(st_max.nodos_terminales, 1)

    def test_decision_minimax_elige_caida_y_limpia_en_cierre(self) -> None:


        c7_j = Carta("7", "♥")
        ck_j = Carta("K", "♥")
        c7_m = Carta("7", "♦")
        estado = EstadoJuego(
            manos=((ck_j, c7_j), (), (), ()),
            mesa=(c7_m,),
            jugador_actual=1,
            ultima_carta=c7_m,
            ultimo_jugador=4,
        )
        res = decision_minimax(estado, profundidad_limite=None)
        self.assertIsNotNone(res.accion_recomendada)
        self.assertEqual(res.accion_recomendada.carta.valor, "7")
        self.assertTrue(res.accion_recomendada.es_caida)
        self.assertTrue(res.accion_recomendada.es_limpia)
        self.assertGreater(res.nodos_evaluados, 0)
        self.assertGreaterEqual(res.tiempo_segundos, 0.0)
        self.assertEqual(len(res.ranking), 2)
        self.assertGreater(res.ranking[0].valor, res.ranking[1].valor)

    def test_valor_min_minimiza_utilidad_max(self) -> None:

        c7_j2 = Carta("7", "♣")
        cq_j2 = Carta("Q", "♣")
        c7_m = Carta("7", "♠")
        estado = EstadoJuego(
            manos=((), (c7_j2, cq_j2), (), ()),
            mesa=(c7_m,),
            jugador_actual=2,
            ultima_carta=c7_m,
            ultimo_jugador=1,
        )
        st = EstadisticasBusqueda()
        val = valor_min(estado, 0, None, PesosHeuristica(), st)

        self.assertAlmostEqual(val, -9.0)
        res = decision_minimax(estado, profundidad_limite=None)
        self.assertEqual(res.accion_recomendada.carta.valor, "7")
        self.assertAlmostEqual(res.valor, -9.0)

    def test_control_profundidad_y_conteo_nodos(self) -> None:
        mano1 = parsear_lista_cartas("K, A, 5, 2")
        oc = set(mano1)
        m2 = parsear_lista_cartas("3, 4, 6, J", oc); oc |= set(m2)
        m3 = parsear_lista_cartas("3, 4, 6, J", oc); oc |= set(m3)
        m4 = parsear_lista_cartas("3, 4, 6, Q", oc)
        estado = EstadoJuego(
            manos=(tuple(mano1), tuple(m2), tuple(m3), tuple(m4)),
            mesa=(),
            jugador_actual=1,
        )
        res_p0 = decision_minimax(estado, profundidad_limite=0)
        res_p1 = decision_minimax(estado, profundidad_limite=1)
        res_p2 = decision_minimax(estado, profundidad_limite=2)

        self.assertEqual(res_p0.nodos_evaluados, 1)
        self.assertIsNone(res_p0.accion_recomendada)
        self.assertEqual(res_p1.nodos_evaluados, 1 + len(res_p1.ranking))
        self.assertGreater(res_p1.nodos_evaluados, res_p0.nodos_evaluados)
        self.assertGreater(res_p2.nodos_evaluados, res_p1.nodos_evaluados)
        self.assertGreaterEqual(res_p2.tiempo_segundos, 0.0)

    def test_escenario_profesor_k_en_mesa_vacia(self) -> None:
        mano1 = parsear_lista_cartas("K, A, 5, 2, 7")
        oc = set(mano1)
        m2 = parsear_lista_cartas("3, 4, 6, J, Q", oc); oc |= set(m2)
        m3 = parsear_lista_cartas("3, 4, 6, J, Q", oc); oc |= set(m3)
        m4 = parsear_lista_cartas("3, 4, 6, J, Q", oc)
        estado = EstadoJuego(
            manos=(tuple(mano1), tuple(m2), tuple(m3), tuple(m4)),
            mesa=(),
            jugador_actual=1,
        )
        res = decision_minimax(estado, profundidad_limite=4)
        self.assertEqual(len(res.ranking), 5)
        self.assertEqual(res.accion_recomendada.carta.valor, "K")

    def test_mano_de_una_sola_carta(self) -> None:
        estado = EstadoJuego(
            manos=((Carta("Q", "♠"),), (Carta("3", "♦"),), (), ()),
            mesa=(),
            jugador_actual=1,
        )
        res = decision_minimax(estado, profundidad_limite=4)
        self.assertEqual(len(res.ranking), 1)
        self.assertEqual(res.accion_recomendada.carta.valor, "Q")

    def test_profundidad_negativa_lanza_error(self) -> None:
        estado = EstadoJuego(manos=((), (), (), ()), mesa=(), jugador_actual=1)
        with self.assertRaises(ValueError):
            decision_minimax(estado, profundidad_limite=-1)


    def test_construir_manos_desde_dominio_posicion_y_unicidad(self) -> None:
        from src.minimax import construir_manos_desde_dominio
        mano1 = parsear_lista_cartas("K, A, 5, 2, 7")
        mesa = parsear_lista_cartas("3, 4", set(mano1))
        manos = construir_manos_desde_dominio(mano1, mesa, mesa, posicion_en_ronda=3, semilla=7)

        self.assertEqual(len(manos[0]), 5)
        self.assertEqual(len(manos[1]), 5)
        self.assertEqual(len(manos[2]), 4)
        self.assertEqual(len(manos[3]), 4)
        todas = list(manos[0] + manos[1] + manos[2] + manos[3]) + list(mesa)
        self.assertEqual(len(todas), len(set(todas)))

if __name__ == "__main__":
    unittest.main()
