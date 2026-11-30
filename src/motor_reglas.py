"""
Motor de reglas (componente simbólico del sistema híbrido).

Carga las reglas IF-THEN de reglas/reglas_experto.json y las evalúa sobre un
paciente. Implementación completa: Sprint 1.
"""

import json
from pathlib import Path

RUTA_REGLAS = Path(__file__).resolve().parent.parent / "reglas" / "reglas_experto.json"


def cargar_reglas(ruta: Path = RUTA_REGLAS) -> dict:
    """Lee la base de conocimiento del experto en formato JSON."""
    with open(ruta, encoding="utf-8") as archivo:
        return json.load(archivo)
