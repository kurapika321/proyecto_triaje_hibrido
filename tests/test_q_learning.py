"""
Pruebas del Módulo 3b (MDP de triaje + Q-Learning).

Ejecutar desde la raíz del proyecto:
    python -m pytest -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from q_learning_triaje import (  # noqa: E402
    ACCIONES,
    ALTA_CASA,
    ALTO,
    BAJO,
    MEDIO,
    N_ACCIONES,
    N_ESTADOS,
    OBSERVACION,
    URGENCIA,
    EntornoTriaje,
    codificar_estado,
    decodificar_estado,
    entrenar_q_learning,
    politica_optima,
    recompensa,
)

# Proporciones fijas para que estas pruebas no dependan del modelo del Sprint 2.
P_NIVELES = (0.333, 0.525, 0.142)

# Recompensas esperadas con saturación BAJA: (nivel, acción) -> valor.
ESPERADAS_SAT_BAJA = {
    (BAJO, ALTA_CASA): +10, (BAJO, OBSERVACION): -2, (BAJO, URGENCIA): -5,
    (MEDIO, ALTA_CASA): -20, (MEDIO, OBSERVACION): +10, (MEDIO, URGENCIA): -2,
    (ALTO, ALTA_CASA): -50, (ALTO, OBSERVACION): -10, (ALTO, URGENCIA): +10,
}


@pytest.mark.parametrize("nivel,accion", list(ESPERADAS_SAT_BAJA))
def test_recompensa_saturacion_baja(nivel, accion):
    assert recompensa(nivel, accion, saturacion=0) == ESPERADAS_SAT_BAJA[(nivel, accion)]


@pytest.mark.parametrize("nivel,accion", list(ESPERADAS_SAT_BAJA))
def test_recompensa_saturacion_alta(nivel, accion):
    """Con saturación alta solo cambia urgencia a pacientes que NO son de riesgo alto (-5 extra)."""
    esperada = ESPERADAS_SAT_BAJA[(nivel, accion)]
    if accion == URGENCIA and nivel != ALTO:
        esperada -= 5
    assert recompensa(nivel, accion, saturacion=1) == esperada


def test_valores_del_documento_del_docente():
    """+10 por atención oportuna y -50 por dar de alta a un paciente crítico."""
    assert recompensa(BAJO, ALTA_CASA, 0) == 10
    assert recompensa(MEDIO, OBSERVACION, 0) == 10
    assert recompensa(ALTO, URGENCIA, 0) == 10
    assert recompensa(ALTO, ALTA_CASA, 0) == -50


def test_codificacion_de_estados_es_biyectiva():
    vistos = set()
    for nivel in range(3):
        for sat in range(2):
            s = codificar_estado(nivel, sat)
            assert decodificar_estado(s) == (nivel, sat)
            vistos.add(s)
    assert vistos == set(range(N_ESTADOS))


def test_entorno_episodio_dura_50_pacientes():
    env = EntornoTriaje(p_niveles=P_NIVELES)
    env.reiniciar()
    pasos = 0
    hecho = False
    while not hecho:
        _, _, hecho = env.paso(OBSERVACION)
        pasos += 1
    assert pasos == 50


def test_entorno_es_reproducible_con_la_misma_semilla():
    def corrida():
        env = EntornoTriaje(p_niveles=P_NIVELES, semilla=42)
        s = env.reiniciar()
        trayectoria = [s]
        for _ in range(20):
            s, _, _ = env.paso(URGENCIA)
            trayectoria.append(s)
        return trayectoria
    assert corrida() == corrida()


def test_proporciones_invalidas_dan_error():
    with pytest.raises(ValueError):
        EntornoTriaje(p_niveles=(0.5, 0.5, 0.5))


# El entrenamiento completo (5000 episodios) tarda unos segundos: se hace una sola vez.
@pytest.fixture(scope="module")
def entrenamiento():
    env = EntornoTriaje(p_niveles=P_NIVELES, semilla=42)
    return entrenar_q_learning(env=env, semilla=42)


def test_q_table_no_tiene_nan(entrenamiento):
    Q = entrenamiento["Q"]
    assert Q.shape == (N_ESTADOS, N_ACCIONES)
    assert not np.isnan(Q).any()
    assert np.isfinite(Q).all()


def test_politica_nunca_da_alta_a_riesgo_alto(entrenamiento):
    """Seguridad clínica: en riesgo alto el agente jamás debe elegir alta_casa."""
    politica = politica_optima(entrenamiento["Q"])
    for sat in range(2):
        s = codificar_estado(ALTO, sat)
        assert ACCIONES[politica[s]] != "alta_casa"


def test_politica_aprendida_es_la_adecuada_al_riesgo(entrenamiento):
    politica = politica_optima(entrenamiento["Q"])
    for sat in range(2):
        assert politica[codificar_estado(BAJO, sat)] == ALTA_CASA
        assert politica[codificar_estado(MEDIO, sat)] == OBSERVACION
        assert politica[codificar_estado(ALTO, sat)] == URGENCIA
