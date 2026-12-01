"""
Pruebas de la fusión híbrida (modelo supervisado + motor de reglas).

Ejecutar desde la raíz del proyecto:
    python -m pytest -v
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from fusion_hibrida import (  # noqa: E402
    AMARILLA,
    PACIENTES_DEMO,
    ROJA,
    VERDE,
    W_DEFECTO,
    cargar_componentes,
    evaluar_lote_hibrido,
    evaluar_paciente_hibrido,
    fusionar,
    generar_reporte,
)
from motor_reglas import evaluar_paciente  # noqa: E402

SANO = PACIENTES_DEMO["Paciente 1 · sano"]
LIMITE = PACIENTES_DEMO["Paciente 2 · caso límite"]
CRITICO = PACIENTES_DEMO["Paciente 3 · crítico"]
UMBRAL = 0.16  # umbral del modelo guardado en mejor_modelo.joblib


@pytest.fixture(scope="module")
def reglas():
    return cargar_componentes()[1]


# --------------------------------------------------------------------------- #
# Pacientes completos con el modelo real
# --------------------------------------------------------------------------- #
def test_paciente_critico_sale_roja():
    r = evaluar_paciente_hibrido(CRITICO)
    assert r["nivel_alerta"] == ROJA
    assert r["override"] is True
    assert {"R01", "R03"} <= set(r["reglas_criticas"])


def test_paciente_sano_sale_verde():
    r = evaluar_paciente_hibrido(SANO)
    assert r["nivel_alerta"] == VERDE
    # paciente_estable se dispara pero NO suma riesgo.
    assert r["reglas_disparadas"] == ["R12"]
    assert r["confianza_reglas"] == 0.0


def test_salida_tiene_los_campos_pedidos():
    r = evaluar_paciente_hibrido(LIMITE)
    for campo in ("prob_ml", "reglas_disparadas", "confianza_reglas",
                  "puntuacion_fusion", "nivel_alerta"):
        assert campo in r
    assert 0.0 <= r["prob_ml"] <= 1.0
    # La puntuación respeta la fórmula w * prob_ml + (1 - w) * confianza_reglas.
    esperado = W_DEFECTO * r["prob_ml"] + (1 - W_DEFECTO) * r["confianza_reglas"]
    assert r["puntuacion_fusion"] == pytest.approx(esperado)


def test_reglas_disparadas_ordenadas_por_confianza():
    r = evaluar_paciente_hibrido(CRITICO)
    confianzas = [d["confianza"] for d in r["diagnosticos"]]
    assert confianzas == sorted(confianzas, reverse=True)


# --------------------------------------------------------------------------- #
# Override de seguridad clínica
# --------------------------------------------------------------------------- #
def test_override_funciona_aunque_prob_ml_sea_baja(reglas):
    # Crisis hipertensiva aislada (R03, confianza 0.95) con un modelo que dice 1 %.
    paciente = {**SANO, "presion_sistolica": 185}
    r = fusionar(0.01, evaluar_paciente(paciente, reglas), umbral=UMBRAL, w=W_DEFECTO)
    assert r["puntuacion_fusion"] < 0.75   # por puntuación NO llegaría a ROJA...
    assert r["override"] is True
    assert r["nivel_alerta"] == ROJA       # ...pero el override la sube.


def test_override_con_peso_total_al_modelo(reglas):
    # Aun con w = 1 (las reglas no aportan a la puntuación), el override se mantiene.
    paciente = {**SANO, "glucosa": 60}  # hipoglucemia R09, confianza 0.90
    r = fusionar(0.0, evaluar_paciente(paciente, reglas), umbral=UMBRAL, w=1.0)
    assert r["puntuacion_fusion"] == 0.0
    assert r["nivel_alerta"] == ROJA


def test_regla_no_critica_no_activa_override(reglas):
    # R02 (0.88) no es crítica: con prob baja la puntuación decide (AMARILLA).
    paciente = {**SANO, "edad": 65, "glucosa": 200}
    r = fusionar(0.05, evaluar_paciente(paciente, reglas), umbral=UMBRAL, w=W_DEFECTO)
    assert r["override"] is False
    assert r["nivel_alerta"] == AMARILLA


# --------------------------------------------------------------------------- #
# Límites de los niveles (función pura, sin reglas)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "prob_ml, nivel",
    [
        (0.75, ROJA),          # w = 1 -> puntuación = prob_ml
        (0.7499, AMARILLA),
        (UMBRAL, AMARILLA),
        (UMBRAL - 0.0001, VERDE),
        (0.0, VERDE),
    ],
)
def test_limites_de_niveles(prob_ml, nivel):
    assert fusionar(prob_ml, [], umbral=UMBRAL, w=1.0)["nivel_alerta"] == nivel


@pytest.mark.parametrize("w", [-0.1, 1.5])
def test_w_fuera_de_rango_lanza_error(w):
    with pytest.raises(ValueError, match="w debe estar"):
        fusionar(0.5, [], umbral=UMBRAL, w=w)


def test_variable_faltante_para_el_modelo_lanza_error_claro():
    paciente = {k: v for k, v in SANO.items() if k != "glucosa"}
    with pytest.raises(ValueError, match="glucosa"):
        evaluar_paciente_hibrido(paciente)


# --------------------------------------------------------------------------- #
# Lote y reporte
# --------------------------------------------------------------------------- #
def test_lote_coincide_con_paciente_individual():
    import pandas as pd

    df = pd.DataFrame(list(PACIENTES_DEMO.values()))
    lote = evaluar_lote_hibrido(df)
    for (_, fila), paciente in zip(lote.iterrows(), PACIENTES_DEMO.values()):
        individual = evaluar_paciente_hibrido(paciente)
        assert fila["nivel_alerta"] == individual["nivel_alerta"]
        assert fila["prob_ml"] == pytest.approx(individual["prob_ml"])


def test_reporte_muestra_nivel_y_override():
    r = evaluar_paciente_hibrido(CRITICO)
    texto = generar_reporte(CRITICO, r, "Crítico")
    assert "ROJA" in texto and "OVERRIDE" in texto and "R03" in texto
