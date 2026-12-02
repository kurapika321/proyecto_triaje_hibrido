"""
Pruebas del Módulo 4 — CNN para radiografías de tórax.

- Las pruebas del MODO PRECALCULADO (sin PyTorch) corren en cualquier computadora:
  usan un JSON y una imagen temporales, así que no dependen del ZIP de Colab.
- Las pruebas del MODELO REAL se saltan solas si PyTorch o resultados/cnn_mejor.pt
  no están disponibles.

Ejecutar desde la raíz:
    python -m pytest -v
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import cnn_radiografia as cnn  # noqa: E402
from cnn_radiografia import (  # noqa: E402
    CLASES,
    ORIGEN_COLAB,
    ORIGEN_LOCAL,
    RUTA_DEMO,
    RUTA_MODELO,
    RUTA_PREDICCIONES,
    predecir_imagen,
)


# --------------------------------------------------------------------------- #
# Modo precalculado (sin PyTorch)
# --------------------------------------------------------------------------- #
@pytest.fixture
def demo_temporal(tmp_path):
    """Imagen y JSON de predicciones falsos, con el mismo formato que genera Colab."""
    imagen = tmp_path / "neumonia_clara.png"
    Image.fromarray(np.full((64, 64), 128, dtype=np.uint8)).save(imagen)
    predicciones = tmp_path / "cnn_predicciones_demo.json"
    predicciones.write_text(json.dumps({
        "neumonia_clara.png": {"clase": "NEUMONÍA", "prob_neumonia": 0.987,
                               "real": "NEUMONÍA", "indice_test": 7},
    }, ensure_ascii=False), encoding="utf-8")
    return imagen, predicciones


def test_sin_torch_usa_prediccion_precalculada(demo_temporal):
    imagen, predicciones = demo_temporal
    r = predecir_imagen(imagen, ruta_predicciones=predicciones, usar_torch=False)
    assert r == {"clase": "NEUMONÍA", "prob_neumonia": 0.987, "origen": ORIGEN_COLAB}


def test_sin_torch_busca_por_nombre_sin_importar_la_carpeta(demo_temporal, tmp_path):
    _, predicciones = demo_temporal
    otra = tmp_path / "otra_carpeta" / "neumonia_clara.png"  # no necesita existir
    r = predecir_imagen(str(otra), ruta_predicciones=predicciones, usar_torch=False)
    assert r["origen"] == ORIGEN_COLAB


def test_sin_modelo_tambien_usa_precalculada(demo_temporal, tmp_path):
    imagen, predicciones = demo_temporal
    r = predecir_imagen(imagen, ruta_modelo=tmp_path / "no_existe.pt",
                        ruta_predicciones=predicciones)
    assert r["origen"] == ORIGEN_COLAB


def test_sin_torch_imagen_desconocida_lanza_error_claro(demo_temporal, tmp_path):
    _, predicciones = demo_temporal
    with pytest.raises(RuntimeError, match="no tiene predicción precalculada"):
        predecir_imagen(tmp_path / "radiografia_nueva.png", ruta_predicciones=predicciones,
                        usar_torch=False)


def test_sin_torch_arreglo_lanza_error_claro(demo_temporal):
    _, predicciones = demo_temporal
    with pytest.raises(RuntimeError, match="por su ruta"):
        predecir_imagen(np.zeros((64, 64), dtype=np.uint8), ruta_predicciones=predicciones,
                        usar_torch=False)


def test_sin_torch_y_sin_json_lanza_error_claro(tmp_path):
    with pytest.raises(RuntimeError, match="Tampoco existe"):
        predecir_imagen(tmp_path / "dudosa.png", ruta_predicciones=tmp_path / "no.json",
                        usar_torch=False)


@pytest.mark.skipif(not RUTA_PREDICCIONES.exists(),
                    reason="Falta resultados/cnn_predicciones_demo.json (ZIP de Colab)")
def test_json_real_cubre_las_tres_imagenes_de_demo():
    predicciones = json.loads(RUTA_PREDICCIONES.read_text(encoding="utf-8"))
    assert set(predicciones) == {"normal_clara.png", "neumonia_clara.png", "dudosa.png"}
    for nombre, registro in predicciones.items():
        assert registro["clase"] in CLASES
        assert 0.0 <= registro["prob_neumonia"] <= 1.0
        assert (RUTA_DEMO / nombre).exists(), f"Falta data/demo/{nombre}"
    assert predicciones["normal_clara.png"]["clase"] == "NORMAL"
    assert predicciones["neumonia_clara.png"]["clase"] == "NEUMONÍA"
    assert abs(predicciones["dudosa.png"]["prob_neumonia"] - 0.5) < 0.25


# --------------------------------------------------------------------------- #
# Modelo real (requiere PyTorch y cnn_mejor.pt)
# --------------------------------------------------------------------------- #
requiere_modelo = pytest.mark.skipif(
    not (cnn.TORCH_DISPONIBLE and RUTA_MODELO.exists()),
    reason="Requiere PyTorch (requirements-cnn.txt) y resultados/cnn_mejor.pt",
)


@requiere_modelo
def test_arquitectura_coincide_con_el_modelo_de_colab():
    # load_state_dict es estricto: si el notebook y el módulo difieren en una capa, falla.
    modelo, punto = cnn.cargar_modelo()
    assert cnn.contar_parametros(modelo) > 0
    assert punto["tamano"] == 64


@requiere_modelo
def test_modelo_local_reproduce_las_predicciones_de_colab():
    predicciones = json.loads(RUTA_PREDICCIONES.read_text(encoding="utf-8"))
    for nombre, registro in predicciones.items():
        r = predecir_imagen(RUTA_DEMO / nombre)
        assert r["origen"] == ORIGEN_LOCAL
        assert r["clase"] == registro["clase"]
        assert r["prob_neumonia"] == pytest.approx(registro["prob_neumonia"], abs=1e-3)


@requiere_modelo
def test_ruta_array_y_pil_dan_el_mismo_resultado():
    ruta = RUTA_DEMO / "neumonia_clara.png"
    arreglo = np.array(Image.open(ruta))
    por_ruta = predecir_imagen(ruta)
    assert predecir_imagen(arreglo) == por_ruta
    assert predecir_imagen(Image.open(ruta)) == por_ruta


@requiere_modelo
def test_entrada_invalida_lanza_error_claro():
    with pytest.raises(TypeError, match="acepta"):
        predecir_imagen(12345)
    with pytest.raises(ValueError, match="2D o 3D"):
        predecir_imagen(np.zeros(10))
