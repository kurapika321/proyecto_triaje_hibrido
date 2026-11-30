"""Pruebas del motor de reglas (se amplían en Sprint 1)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from motor_reglas import cargar_reglas  # noqa: E402

VARIABLES_ESPERADAS = [
    "fiebre",
    "edad",
    "presion_sistolica",
    "presion_diastolica",
    "bmi",
    "glucosa",
    "tos_seca",
]


def test_reglas_cargan_y_declaran_variables_exactas():
    base = cargar_reglas()
    assert base["variables"] == VARIABLES_ESPERADAS
    assert isinstance(base["reglas"], list)
