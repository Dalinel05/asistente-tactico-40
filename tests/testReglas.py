import unittest

from src.modelo import Carta
from src.reglas40 import captura_suma


class TestReglas(unittest.TestCase):

    def test_suma(self):

        carta = Carta("7", "C")

        a = Carta("2", "D")
        b = Carta("5", "T")

        mesa = (a, b)

        self.assertEqual(
            captura_suma(carta, mesa),
            [(a, b)]
        )