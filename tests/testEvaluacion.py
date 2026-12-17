import unittest

from src.modelo import Carta, Estado, Accion, estado_inicial
from src.transiciones import resultado
from src.evaluacion import (
    es_terminal,
    utilidad,
    evaluar,
    riesgo_caida,
    sinergia_mano
)


class TestEvaluacion(unittest.TestCase):

    def test_descarte(self):
        estado = estado_inicial()
        carta = estado.manos[0][0]

        nuevo = resultado(estado, Accion(carta))

        self.assertEqual(len(nuevo.manos[0]), 4)
        self.assertEqual(nuevo.mesa, (carta,))
        self.assertEqual(nuevo.turno, 2)
        self.assertEqual(len(estado.manos[0]), 5)

    def test_captura_suma(self):
        seis = Carta("6", "C")
        dos = Carta("2", "D")
        cuatro = Carta("4", "T")
        reina = Carta("Q", "P")

        estado = Estado(
            manos=((seis,), (), (), ()),
            mesa=(dos, cuatro, reina)
        )

        accion = Accion(seis, (dos, cuatro))
        nuevo = resultado(estado, accion)

        self.assertEqual(nuevo.mesa, (reina,))
        self.assertEqual(nuevo.carton, (3, 0))
        self.assertEqual(nuevo.puntos, (0, 0))

    def test_caida_y_limpia(self):
        carta = Carta("5", "C")
        mesa = Carta("5", "P")

        estado = Estado(
            manos=((carta,), (), (), ()),
            mesa=(mesa,),
            turno=1,
            ultima_carta=mesa,
            ultimo_jugador=4
        )

        nuevo = resultado(
            estado,
            Accion(carta, (mesa,))
        )

        self.assertEqual(nuevo.puntos, (4, 0))
        self.assertEqual(nuevo.carton, (2, 0))
        self.assertEqual(nuevo.mesa, ())

    def test_estado_terminal(self):
        estado = Estado(manos=((), (), (), ()))

        self.assertTrue(es_terminal(estado))
        self.assertFalse(es_terminal(estado_inicial()))

    def test_utilidad(self):
        estado = Estado(
            manos=((), (), (), ()),
            puntos=(6, 2),
            carton=(8, 5)
        )

        self.assertAlmostEqual(utilidad(estado), 4.6)

    def test_riesgo_caida(self):
        carta = Carta("5", "C")
        rival = Carta("5", "D")

        estado = Estado(
            manos=((), (rival,), (), ()),
            mesa=(carta,),
            turno=2,
            ultima_carta=carta,
            ultimo_jugador=1
        )

        self.assertEqual(riesgo_caida(estado), 1)
        self.assertAlmostEqual(evaluar(estado), -2.0)

    def test_sinergia(self):
        mano = (
            Carta("A", "C"),
            Carta("2", "C"),
            Carta("5", "C"),
            Carta("7", "C")
        )

        self.assertEqual(sinergia_mano(mano), 3)

    def test_evaluacion_inicial(self):
        self.assertAlmostEqual(
            evaluar(estado_inicial()), 0.0
        )


if __name__ == "__main__":
    unittest.main()