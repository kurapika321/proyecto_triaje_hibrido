"""
Pruebas del Módulo 1 — Motor de Conocimiento Experto.

Ejecutar desde la raíz del proyecto:
    python -m pytest -v
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from motor_reglas import (  # noqa: E402
    VARIABLES_PERMITIDAS,
    ErrorBaseConocimiento,
    cargar_reglas,
    evaluar_dataset,
    evaluar_paciente,
)


# --------------------------------------------------------------------------- #
# Datos de apoyo
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def reglas():
    return cargar_reglas()


# Paciente sano de referencia: solo debe disparar R12 (paciente_estable).
# Cada prueba límite parte de él y cambia ÚNICAMENTE las variables que le
# interesan, así sabemos que el disparo se debe a ese cambio.
SANO = {
    "fiebre": 36.8,
    "edad": 35,
    "presion_sistolica": 120,
    "presion_diastolica": 78,
    "bmi": 24.0,
    "glucosa": 95,
    "tos_seca": False,
}


def ids_disparados(reglas, **cambios):
    """Ids que se disparan para el paciente sano modificado con `cambios`."""
    paciente = {**SANO, **cambios}
    return [d["id"] for d in evaluar_paciente(paciente, reglas)]


def escribir_json(tmp_path, contenido) -> Path:
    ruta = tmp_path / "reglas.json"
    texto = contenido if isinstance(contenido, str) else json.dumps(contenido)
    ruta.write_text(texto, encoding="utf-8")
    return ruta


def regla_valida(**cambios):
    regla = {
        "id": "R01",
        "descripcion": "prueba",
        "condiciones": [{"variable": "fiebre", "operador": ">", "valor": 38.5}],
        "conclusion": "x",
        "confianza": 0.9,
    }
    regla.update(cambios)
    return regla


# --------------------------------------------------------------------------- #
# Base de conocimiento real
# --------------------------------------------------------------------------- #
def test_base_real_es_valida_y_tiene_entre_10_y_12_reglas(reglas):
    assert 10 <= len(reglas) <= 12
    for regla in reglas:
        for condicion in regla["condiciones"]:
            assert condicion["variable"] in VARIABLES_PERMITIDAS


def test_reglas_obligatorias_r01_r02_tal_cual(reglas):
    por_id = {r["id"]: r for r in reglas}
    assert por_id["R01"]["conclusion"] == "sospecha_infeccion_respiratoria"
    assert por_id["R01"]["confianza"] == 0.92
    assert por_id["R02"]["conclusion"] == "riesgo_metabolico_alto"
    assert por_id["R02"]["confianza"] == 0.88


# --------------------------------------------------------------------------- #
# Casos LÍMITE por regla: (regla, cambios al paciente sano, ¿debe dispararse?)
# --------------------------------------------------------------------------- #
CASOS_LIMITE = [
    # R01: fiebre > 38.5 Y tos_seca == true
    ("R01", {"fiebre": 38.5, "tos_seca": True}, False),
    ("R01", {"fiebre": 38.6, "tos_seca": True}, True),
    ("R01", {"fiebre": 39.5, "tos_seca": False}, False),
    # R02: glucosa > 180 Y edad >= 60
    ("R02", {"glucosa": 180, "edad": 60}, False),
    ("R02", {"glucosa": 181, "edad": 60}, True),
    ("R02", {"glucosa": 181, "edad": 59}, False),
    # R03: presion_sistolica >= 180
    ("R03", {"presion_sistolica": 179}, False),
    ("R03", {"presion_sistolica": 180}, True),
    # R04: presion_diastolica >= 120
    ("R04", {"presion_sistolica": 170, "presion_diastolica": 119}, False),
    ("R04", {"presion_sistolica": 170, "presion_diastolica": 120}, True),
    # R05: 140 <= presion_sistolica < 180
    ("R05", {"presion_sistolica": 139}, False),
    ("R05", {"presion_sistolica": 140}, True),
    ("R05", {"presion_sistolica": 179}, True),
    ("R05", {"presion_sistolica": 180}, False),
    # R06: 90 <= presion_diastolica < 120
    ("R06", {"presion_diastolica": 89}, False),
    ("R06", {"presion_diastolica": 90}, True),
    ("R06", {"presion_sistolica": 170, "presion_diastolica": 120}, False),
    # R07: presion_sistolica < 90
    ("R07", {"presion_sistolica": 90, "presion_diastolica": 60}, False),
    ("R07", {"presion_sistolica": 89, "presion_diastolica": 60}, True),
    # R08: bmi >= 30 Y glucosa >= 126
    ("R08", {"bmi": 29.9, "glucosa": 130}, False),
    ("R08", {"bmi": 30.0, "glucosa": 126}, True),
    ("R08", {"bmi": 30.0, "glucosa": 125}, False),
    # R09: glucosa < 70
    ("R09", {"glucosa": 70}, False),
    ("R09", {"glucosa": 69}, True),
    # R10: fiebre >= 38.0 Y edad < 5
    ("R10", {"fiebre": 38.0, "edad": 4}, True),
    ("R10", {"fiebre": 38.0, "edad": 5}, False),
    ("R10", {"fiebre": 37.9, "edad": 4}, False),
    # R11: fiebre >= 38.0 Y edad >= 65
    ("R11", {"fiebre": 38.0, "edad": 65}, True),
    ("R11", {"fiebre": 38.0, "edad": 64}, False),
    ("R11", {"fiebre": 37.9, "edad": 65}, False),
    # R12: paciente estable (todos los signos en rango normal)
    ("R12", {}, True),
    ("R12", {"fiebre": 37.5}, False),
    ("R12", {"glucosa": 126}, False),
    ("R12", {"presion_diastolica": 90}, False),
]


@pytest.mark.parametrize(
    "id_regla, cambios, se_dispara",
    CASOS_LIMITE,
    ids=[f"{r}-{c}-{'dispara' if e else 'no_dispara'}" for r, c, e in CASOS_LIMITE],
)
def test_casos_limite(reglas, id_regla, cambios, se_dispara):
    assert (id_regla in ids_disparados(reglas, **cambios)) is se_dispara


# --------------------------------------------------------------------------- #
# Pacientes completos
# --------------------------------------------------------------------------- #
def test_paciente_sano_no_dispara_reglas_de_riesgo(reglas):
    resultado = evaluar_paciente(SANO, reglas)
    assert [d["conclusion"] for d in resultado] == ["paciente_estable"]


def test_paciente_critico_dispara_varias_reglas_ordenadas_por_confianza(reglas):
    critico = {
        "fiebre": 39.5,
        "edad": 70,
        "presion_sistolica": 185,
        "presion_diastolica": 120,
        "bmi": 33.0,
        "glucosa": 250,
        "tos_seca": True,
    }
    resultado = evaluar_paciente(critico, reglas)
    ids = [d["id"] for d in resultado]
    assert set(ids) == {"R01", "R02", "R03", "R04", "R08", "R11"}

    confianzas = [d["confianza"] for d in resultado]
    assert confianzas == sorted(confianzas, reverse=True)
    assert resultado[0]["conclusion"] == "crisis_hipertensiva"
    # Cada diagnóstico trae exactamente los campos pedidos.
    assert set(resultado[0]) == {"id", "conclusion", "confianza", "descripcion"}


def test_paciente_estable_es_excluyente_con_reglas_de_riesgo(reglas):
    """En el dataset real, R12 nunca debe coincidir con una regla de riesgo."""
    df = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "dataset_clinico.csv")
    salida = evaluar_dataset(df, reglas)
    estables = salida["reglas_disparadas"].str.contains("R12")
    assert (salida.loc[estables, "reglas_disparadas"] == "R12").all()


# --------------------------------------------------------------------------- #
# Tipos de tos_seca
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("valor", [True, 1, 1.0, "True", "true", " TRUE ", np.True_])
def test_tos_seca_verdadera_en_distintos_formatos(reglas, valor):
    assert "R01" in ids_disparados(reglas, fiebre=39.0, tos_seca=valor)


@pytest.mark.parametrize("valor", [False, 0, 0.0, "False", "false", np.False_])
def test_tos_seca_falsa_en_distintos_formatos(reglas, valor):
    assert "R01" not in ids_disparados(reglas, fiebre=39.0, tos_seca=valor)


# --------------------------------------------------------------------------- #
# Datos faltantes o inválidos: advertencia, nunca KeyError
# --------------------------------------------------------------------------- #
def test_variable_faltante_no_truena_y_advierte(reglas):
    paciente = {k: v for k, v in SANO.items() if k != "glucosa"}
    paciente.update(edad=70)
    with pytest.warns(UserWarning, match="glucosa"):
        resultado = evaluar_paciente(paciente, reglas)
    ids = [d["id"] for d in resultado]
    assert "R02" not in ids and "R09" not in ids


@pytest.mark.parametrize("vacio", [None, float("nan")])
def test_valor_vacio_se_trata_como_faltante(reglas, vacio):
    with pytest.warns(UserWarning, match="fiebre"):
        ids = ids_disparados(reglas, fiebre=vacio, tos_seca=True)
    assert "R01" not in ids


def test_valor_invalido_advierte_sin_tronar(reglas):
    with pytest.warns(UserWarning, match="inválido"):
        ids = ids_disparados(reglas, tos_seca="quizas", fiebre=39.0)
    assert "R01" not in ids


def test_paciente_vacio_no_dispara_nada(reglas):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert evaluar_paciente({}, reglas) == []


# --------------------------------------------------------------------------- #
# JSON inválido: debe dar ErrorBaseConocimiento con mensaje claro
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "contenido, mensaje",
    [
        ("{ esto no es json", "mal formado"),
        ({"reglas": [regla_valida()]}, "sistema"),
        ({"sistema": "x", "reglas": []}, "no vacía"),
        ({"sistema": "x", "reglas": [regla_valida(confianza=1.5)]}, "fuera del rango"),
        ({"sistema": "x", "reglas": [regla_valida(confianza=-0.1)]}, "fuera del rango"),
        ({"sistema": "x", "reglas": [{"id": "R01", "conclusion": "x"}]}, "faltan"),
        (
            {"sistema": "x", "reglas": [regla_valida(condiciones=[
                {"variable": "temperatura", "operador": ">", "valor": 38}])]},
            "no permitida",
        ),
        (
            {"sistema": "x", "reglas": [regla_valida(condiciones=[
                {"variable": "fiebre", "operador": "=>", "valor": 38}])]},
            "operador",
        ),
        (
            {"sistema": "x", "reglas": [regla_valida(condiciones=[
                {"variable": "tos_seca", "operador": ">", "valor": True}])]},
            "solo se permiten",
        ),
        (
            {"sistema": "x", "reglas": [regla_valida(condiciones=[
                {"variable": "fiebre", "operador": ">", "valor": "alta"}])]},
            "numérico",
        ),
        ({"sistema": "x", "reglas": [regla_valida(condiciones=[])]}, "no vacía"),
        ({"sistema": "x", "reglas": [regla_valida(), regla_valida()]}, "repetidos"),
    ],
    ids=[
        "json_mal_formado", "sin_sistema", "reglas_vacias", "confianza_mayor_1",
        "confianza_negativa", "campos_faltantes", "variable_no_permitida",
        "operador_invalido", "operador_no_booleano", "valor_no_numerico",
        "condiciones_vacias", "ids_repetidos",
    ],
)
def test_json_invalido_lanza_error_claro(tmp_path, contenido, mensaje):
    with pytest.raises(ErrorBaseConocimiento, match=mensaje):
        cargar_reglas(escribir_json(tmp_path, contenido))


def test_archivo_inexistente_lanza_error_claro(tmp_path):
    with pytest.raises(ErrorBaseConocimiento, match="No existe"):
        cargar_reglas(tmp_path / "no_existe.json")


# --------------------------------------------------------------------------- #
# evaluar_dataset
# --------------------------------------------------------------------------- #
def test_evaluar_dataset_agrega_columnas(reglas):
    df = pd.DataFrame(
        [
            SANO,
            {**SANO, "presion_sistolica": 190},
            {**SANO, "fiebre": 37.8},  # no dispara ninguna regla
        ]
    )
    salida = evaluar_dataset(df, reglas)

    assert list(salida.columns) == list(df.columns) + [
        "reglas_disparadas", "diagnostico_principal", "confianza_max"
    ]
    assert salida["reglas_disparadas"].tolist() == ["R12", "R03", ""]
    assert salida["diagnostico_principal"].tolist() == [
        "paciente_estable", "crisis_hipertensiva", "sin_regla"
    ]
    # paciente_estable no cuenta como alarma; sin reglas -> 0.0
    assert salida["confianza_max"].tolist() == [0.0, 0.95, 0.0]
    # El DataFrame original no se modifica.
    assert "confianza_max" not in df.columns
