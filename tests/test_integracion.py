"""
Pruebas del sistema integrado (src/sistema_integrado.py) y de la demo final.

NO dependen de PyTorch: la imagen se evalúa con las predicciones precalculadas en Colab
(resultados/cnn_predicciones_demo.json). Para probar la lógica de integración sin depender
de ese JSON, varias pruebas usan un ResultadoImagen construido a mano.

Ejecutar desde la raíz:
    python -m pytest -v
"""

import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ))

import demo_final  # noqa: E402
from fusion_hibrida import AMARILLA, ROJA, VERDE  # noqa: E402
from sistema_integrado import (  # noqa: E402
    AVISO,
    ErrorImagen,
    ResultadoImagen,
    accion_agente,
    asignar_cluster,
    evaluar_paciente_completo,
    generar_reporte,
    integrar_imagen,
)

DEMO = RAIZ / "data" / "demo"
PREDICCIONES = RAIZ / "resultados" / "cnn_predicciones_demo.json"
requiere_demo = pytest.mark.skipif(
    not (PREDICCIONES.exists() and (DEMO / "normal_clara.png").exists()),
    reason="Faltan las imágenes de data/demo/ o el JSON precalculado de Colab",
)

SANO = {"fiebre": 36.5, "edad": 34, "presion_sistolica": 116, "presion_diastolica": 74,
        "bmi": 22.4, "glucosa": 88, "tos_seca": False}
CRITICO = {"fiebre": 39.8, "edad": 68, "presion_sistolica": 150, "presion_diastolica": 95,
           "bmi": 27.5, "glucosa": 135, "tos_seca": True}


def imagen(prob):
    """ResultadoImagen artificial con la misma interpretación que usa el sistema."""
    interp = "indeterminada" if 0.4 <= prob < 0.6 else ("neumonía" if prob >= 0.5 else "normal")
    return ResultadoImagen(True, prob, None, "prueba", interp)


# --------------------------------------------------------------------------- #
# Casos pedidos: crítico -> ROJA, sano -> VERDE, imagen faltante -> error claro
# --------------------------------------------------------------------------- #
@requiere_demo
def test_paciente_critico_sale_roja_con_evidencia_convergente():
    r = evaluar_paciente_completo(CRITICO, DEMO / "neumonia_clara.png")
    assert r["nivel_final"] == ROJA
    assert r["concordancia"] == "evidencia convergente"
    assert "R01" in r["reglas_disparadas"]
    assert r["agente_final"]["accion"] == "urgencia_inmediata"


@requiere_demo
def test_paciente_sano_sale_verde():
    r = evaluar_paciente_completo(SANO, DEMO / "normal_clara.png")
    assert r["nivel_final"] == VERDE
    assert r["concordancia"] == "concordante"
    assert r["agente_final"]["accion"] == "alta_casa"
    assert r["cluster"]["nombre"].startswith("jóvenes sanos")


def test_imagen_inexistente_lanza_error_claro(tmp_path):
    with pytest.raises(ErrorImagen, match="No existe la imagen"):
        evaluar_paciente_completo(SANO, tmp_path / "no_existe.png")


def test_imagen_sin_prediccion_no_truena(tmp_path):
    # Existe, pero sin PyTorch no hay predicción: se avisa y se evalúa con M1-M3.
    otra = tmp_path / "radiografia_nueva.png"
    otra.write_bytes((DEMO / "normal_clara.png").read_bytes() if DEMO.exists() else b"x")
    r = evaluar_paciente_completo(SANO, otra)
    if not r["imagen"]["disponible"]:  # con PyTorch local sí podría evaluarse
        assert r["concordancia"] == "sin imagen"
        assert "no pudo evaluar" in r["imagen"]["aviso"]
        assert r["nivel_final"] == r["nivel_fusion"]


def test_sin_imagen_evalua_los_otros_modulos():
    r = evaluar_paciente_completo(SANO, None)
    assert r["imagen"]["disponible"] is False
    assert r["nivel_final"] == VERDE
    assert "no evaluada" in generar_reporte(r)


def test_variables_faltantes_lanzan_error():
    incompleto = {k: v for k, v in SANO.items() if k != "glucosa"}
    with pytest.raises(ValueError, match="glucosa"):
        evaluar_paciente_completo(incompleto, None)


# --------------------------------------------------------------------------- #
# Lógica de integración (tabla CNN vs. R01)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("nivel", [VERDE, AMARILLA, ROJA])
def test_neumonia_y_r01_refuerzan_a_roja(nivel):
    r = integrar_imagen(nivel, ["R01"], imagen(0.95))
    assert r["nivel"] == ROJA and r["concordancia"] == "evidencia convergente"


def test_neumonia_sin_r01_es_discrepancia_y_sube_verde():
    r = integrar_imagen(VERDE, [], imagen(0.95))
    assert r["concordancia"] == "discrepancia"
    assert r["nivel"] == AMARILLA
    assert any("requiere revisión médica" in n for n in r["notas"])


def test_r01_con_placa_normal_es_discrepancia_y_no_baja():
    r = integrar_imagen(ROJA, ["R01"], imagen(0.02))
    assert r["concordancia"] == "discrepancia"
    assert r["nivel"] == ROJA


@pytest.mark.parametrize("nivel", [AMARILLA, ROJA])
@pytest.mark.parametrize("prob", [0.0, 0.2, 0.45, 0.55])
def test_la_imagen_nunca_baja_el_nivel(nivel, prob):
    for reglas in ([], ["R01"]):
        assert integrar_imagen(nivel, reglas, imagen(prob))["nivel"] == nivel


def test_imagen_indeterminada_no_cambia_el_nivel():
    r = integrar_imagen(VERDE, [], imagen(0.55))
    assert r["nivel"] == VERDE and r["concordancia"] == "imagen indeterminada"


# --------------------------------------------------------------------------- #
# Módulo 3 y reporte
# --------------------------------------------------------------------------- #
def test_agente_sigue_la_politica_aprendida():
    assert accion_agente(VERDE)["accion"] == "alta_casa"
    assert accion_agente(AMARILLA)["accion"] == "observacion"
    assert accion_agente(ROJA, "alta")["accion"] == "urgencia_inmediata"
    with pytest.raises(ValueError):
        accion_agente(VERDE, "media")


def test_cluster_acepta_tos_seca_en_texto():
    assert asignar_cluster({**CRITICO, "tos_seca": "True"}) == asignar_cluster(CRITICO)


@requiere_demo
def test_reporte_tiene_todas_las_secciones():
    texto = generar_reporte(evaluar_paciente_completo(CRITICO, DEMO / "neumonia_clara.png"))
    for seccion in ["SIGNOS VITALES", "[M1]", "[M2]", "FUSIÓN", "[M3]", "AGENTE Q-LEARNING",
                    "[M4]", "INTEGRACIÓN", "NIVEL FINAL", "RECOMENDACIÓN", "prototipo académico"]:
        assert seccion in texto
    assert "NO es un" in AVISO


# --------------------------------------------------------------------------- #
# Demo final
# --------------------------------------------------------------------------- #
def test_demo_avisa_si_la_imagen_no_es_de_data_demo(tmp_path):
    ruta, aviso = demo_final.resolver_imagen("radiografia_del_docente.png")
    assert ruta is None and "AVISO" in aviso and "SIN imagen" in aviso


@requiere_demo
def test_demo_acepta_solo_el_nombre_de_la_imagen():
    ruta, aviso = demo_final.resolver_imagen("dudosa.png")
    assert aviso is None and ruta == DEMO / "dudosa.png"


@requiere_demo
def test_pacientes_de_la_demo_dan_los_tres_niveles():
    niveles = [evaluar_paciente_completo(p, DEMO / img)["nivel_final"]
               for _, p, img in demo_final.PACIENTES]
    assert niveles == [VERDE, AMARILLA, ROJA]
