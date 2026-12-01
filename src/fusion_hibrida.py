"""
Fusión híbrida: combina el modelo supervisado (componente estadístico, Módulo 2)
con el motor de reglas del experto (componente simbólico, Módulo 1).

QUÉ HACE:
    1. Calcula prob_ml: probabilidad de riesgo según el mejor modelo (SVM) guardado
       en resultados/mejor_modelo.joblib.
    2. Evalúa las reglas de reglas/reglas_experto.json REUTILIZANDO motor_reglas.py.
    3. Combina ambas fuentes:

           puntuacion_fusion = w * prob_ml + (1 - w) * confianza_reglas

       donde confianza_reglas es la mayor confianza entre las reglas de RIESGO
       disparadas (paciente_estable no suma riesgo) y w = 0.6 por defecto.
    4. Asigna un nivel de alerta:
           ROJA     - urgencia inmediata : puntuación >= 0.75  o  regla crítica (override)
           AMARILLA - observación        : puntuación >= umbral del modelo (0.16)
           VERDE    - alta a casa        : el resto

POR QUÉ HÍBRIDO:
    El modelo aprende patrones estadísticos pero puede fallar con casos raros; las
    reglas codifican conocimiento médico explícito pero son rígidas. La suma
    ponderada aprovecha ambos y la regla de override garantiza que el conocimiento
    experto nunca sea ignorado en los casos más graves.

Uso:
    python src/fusion_hibrida.py
"""

import sys
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

# Reutilizamos el Módulo 1 en lugar de duplicar código: la carga y validación del
# JSON, la evaluación de reglas y la normalización de tos_seca viven solo allí.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from motor_reglas import (  # noqa: E402
    CONCLUSIONES_SIN_RIESGO,
    RUTA_REGLAS,
    _convertir_valor,
    _es_faltante,
    cargar_reglas,
    evaluar_paciente,
)

# --------------------------------------------------------------------------- #
# Parámetros de la fusión
# --------------------------------------------------------------------------- #
RAIZ = Path(__file__).resolve().parent.parent
RUTA_MODELO = RAIZ / "resultados" / "mejor_modelo.joblib"

# Peso del modelo en la fusión. 0.6 da un poco más de peso al modelo porque
# considera las 7 variables a la vez, mientras que cada regla mira solo 1–2.
# El valor se justifica con el barrido de w en la sección 9 del notebook.
W_DEFECTO = 0.6

# Puntuación a partir de la cual el paciente pasa a urgencia inmediata.
UMBRAL_ROJA = 0.75

# Una regla con confianza >= 0.90 es "crítica" (R01 infección respiratoria,
# R03/R04 crisis hipertensiva, R09 hipoglucemia) y activa el override.
UMBRAL_REGLA_CRITICA = 0.90

ROJA = "ROJA - urgencia inmediata"
AMARILLA = "AMARILLA - observación"
VERDE = "VERDE - alta a casa"


# --------------------------------------------------------------------------- #
# Carga de componentes
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=None)
def cargar_componentes(ruta_modelo=RUTA_MODELO, ruta_reglas=RUTA_REGLAS):
    """
    Carga una sola vez el paquete del modelo (dict con modelo, umbral, variables)
    y las reglas validadas. lru_cache evita releer los archivos en cada paciente.
    """
    paquete = joblib.load(ruta_modelo)
    reglas = cargar_reglas(ruta_reglas)
    return paquete, reglas


# --------------------------------------------------------------------------- #
# Núcleo de la fusión (función pura, sin archivos: fácil de probar)
# --------------------------------------------------------------------------- #
def fusionar(prob_ml: float, diagnosticos: list, umbral: float, w: float = W_DEFECTO) -> dict:
    """
    Combina la probabilidad del modelo con los diagnósticos del motor de reglas.

    diagnosticos: salida de motor_reglas.evaluar_paciente (ya ordenada por confianza).
    umbral:       umbral de decisión del modelo; separa VERDE de AMARILLA.
    """
    if not 0.0 <= w <= 1.0:
        raise ValueError(f"w debe estar en [0, 1]; se recibió {w}.")

    # Solo las reglas de RIESGO aportan a la puntuación. paciente_estable indica
    # ausencia de riesgo; si sumara su 0.70, un paciente sano subiría a AMARILLA.
    de_riesgo = [d for d in diagnosticos if d["conclusion"] not in CONCLUSIONES_SIN_RIESGO]
    confianza_reglas = max((d["confianza"] for d in de_riesgo), default=0.0)

    # Suma ponderada: w controla cuánto pesa cada fuente de conocimiento.
    puntuacion = w * prob_ml + (1 - w) * confianza_reglas

    # Override de seguridad clínica: si se dispara una regla crítica, el nivel
    # nunca baja de ROJA aunque el modelo dé una probabilidad baja.
    # POR QUÉ: el modelo comete Falsos Negativos (pacientes en riesgo con
    # probabilidad baja) y un FN en una crisis hipertensiva o una hipoglucemia
    # puede ser mortal. El conocimiento experto actúa como RED DE SEGURIDAD: estos
    # criterios están validados clínicamente y no dependen de lo que el modelo
    # haya visto en un dataset sintético de 800 pacientes.
    criticas = [d["id"] for d in de_riesgo if d["confianza"] >= UMBRAL_REGLA_CRITICA]
    override = bool(criticas)

    if override or puntuacion >= UMBRAL_ROJA:
        nivel = ROJA
    elif puntuacion >= umbral:
        nivel = AMARILLA
    else:
        nivel = VERDE

    return {
        "prob_ml": float(prob_ml),
        "reglas_disparadas": [d["id"] for d in diagnosticos],
        "diagnosticos": diagnosticos,
        "confianza_reglas": float(confianza_reglas),
        "puntuacion_fusion": float(puntuacion),
        "override": override,
        "reglas_criticas": criticas,
        "nivel_alerta": nivel,
        "w": w,
        "umbral": umbral,
    }


# --------------------------------------------------------------------------- #
# Evaluación de pacientes
# --------------------------------------------------------------------------- #
def _preparar_para_modelo(paciente: dict, variables: list) -> pd.DataFrame:
    """
    Convierte el diccionario del paciente en la fila que espera el modelo.

    A diferencia del motor de reglas (que puede omitir una regla), el modelo
    NECESITA las 7 variables: inventar un valor sería peligroso, así que si falta
    alguna se lanza un error claro en lugar de predecir con datos incompletos.
    """
    faltantes = [v for v in variables if _es_faltante(paciente.get(v))]
    if faltantes:
        raise ValueError(f"Faltan variables para el modelo: {faltantes}.")
    # _convertir_valor (del Módulo 1) normaliza tos_seca: True/"True"/1 -> True.
    fila = {v: _convertir_valor(v, paciente[v]) for v in variables}
    fila["tos_seca"] = int(fila["tos_seca"])  # el modelo se entrenó con 0/1
    return pd.DataFrame([fila], columns=variables)


def evaluar_paciente_hibrido(paciente: dict, w: float = W_DEFECTO,
                             paquete: dict = None, reglas: list = None) -> dict:
    """
    Evalúa un paciente con el sistema híbrido.

    Devuelve un dict con prob_ml, reglas_disparadas (ordenadas por confianza),
    confianza_reglas, puntuacion_fusion y nivel_alerta (más detalles de apoyo).
    paquete y reglas se pueden inyectar (pruebas); si no, se cargan de disco.
    """
    if paquete is None or reglas is None:
        paquete_def, reglas_def = cargar_componentes()
        paquete = paquete or paquete_def
        reglas = reglas or reglas_def

    x = _preparar_para_modelo(paciente, paquete["variables"])
    prob_ml = paquete["modelo"].predict_proba(x)[0, 1]  # probabilidad de Riesgo
    diagnosticos = evaluar_paciente(paciente, reglas)
    return fusionar(prob_ml, diagnosticos, umbral=paquete["umbral"], w=w)


def evaluar_lote_hibrido(df: pd.DataFrame, w: float = W_DEFECTO,
                         paquete: dict = None, reglas: list = None) -> pd.DataFrame:
    """
    Evalúa un DataFrame completo. Las probabilidades se calculan de una sola vez
    (más rápido que paciente por paciente) y las reglas fila por fila.
    """
    if paquete is None or reglas is None:
        paquete, reglas = cargar_componentes()
    variables = paquete["variables"]

    x = df[variables].copy()
    x["tos_seca"] = [int(_convertir_valor("tos_seca", v)) for v in x["tos_seca"]]
    probs = paquete["modelo"].predict_proba(x)[:, 1]

    filas = []
    for prob, paciente in zip(probs, df.to_dict(orient="records")):
        r = fusionar(prob, evaluar_paciente(paciente, reglas), paquete["umbral"], w)
        filas.append({k: r[k] for k in ("prob_ml", "confianza_reglas", "puntuacion_fusion",
                                        "override", "nivel_alerta")}
                     | {"reglas_disparadas": ",".join(r["reglas_disparadas"])})
    return pd.DataFrame(filas, index=df.index)


# --------------------------------------------------------------------------- #
# Reporte legible para la demo
# --------------------------------------------------------------------------- #
def generar_reporte(paciente: dict, resultado: dict, nombre: str = "Paciente") -> str:
    """Arma un reporte de texto con los signos, la evidencia de cada módulo y la decisión."""
    linea = "=" * 66
    partes = [
        linea,
        f"  TRIAJE HÍBRIDO · {nombre}",
        linea,
        "  Signos: "
        f"fiebre {paciente['fiebre']} °C | edad {paciente['edad']} | "
        f"PA {paciente['presion_sistolica']}/{paciente['presion_diastolica']} mmHg",
        f"          IMC {paciente['bmi']} | glucosa {paciente['glucosa']} mg/dL | "
        f"tos seca: {'sí' if _convertir_valor('tos_seca', paciente['tos_seca']) else 'no'}",
        "",
        f"  [Modelo ML]  probabilidad de riesgo = {resultado['prob_ml']:.3f} "
        f"(umbral {resultado['umbral']:.2f})",
        f"  [Reglas]     {len(resultado['diagnosticos'])} regla(s) disparada(s)",
    ]
    for d in resultado["diagnosticos"]:
        marca = "  << CRÍTICA" if d["id"] in resultado["reglas_criticas"] else ""
        partes.append(f"      {d['id']}  {d['conclusion']:<32} conf. {d['confianza']:.2f}{marca}")
    partes += [
        f"               confianza de riesgo de las reglas = {resultado['confianza_reglas']:.2f}",
        "",
        f"  Fusión: {resultado['w']:.1f} × {resultado['prob_ml']:.3f} + "
        f"{1 - resultado['w']:.1f} × {resultado['confianza_reglas']:.2f} = "
        f"{resultado['puntuacion_fusion']:.3f}",
    ]
    if resultado["override"]:
        partes.append(f"  OVERRIDE de seguridad: regla crítica {', '.join(resultado['reglas_criticas'])}"
                      " -> nivel mínimo ROJA")
    partes += [f"  >>> NIVEL DE ALERTA: {resultado['nivel_alerta']}", linea]
    return "\n".join(partes)


# --------------------------------------------------------------------------- #
# Demo con 3 pacientes nuevos (no están en el dataset)
# --------------------------------------------------------------------------- #
PACIENTES_DEMO = {
    "Paciente 1 · sano": {
        "fiebre": 36.7, "edad": 28, "presion_sistolica": 118, "presion_diastolica": 76,
        "bmi": 23.1, "glucosa": 92, "tos_seca": False,
    },
    "Paciente 2 · caso límite": {
        # Cada valor queda justo en el borde de una regla sin cruzarlo.
        "fiebre": 38.5, "edad": 60, "presion_sistolica": 139, "presion_diastolica": 89,
        "bmi": 29.9, "glucosa": 180, "tos_seca": "True",
    },
    "Paciente 3 · crítico": {
        "fiebre": 39.4, "edad": 72, "presion_sistolica": 186, "presion_diastolica": 112,
        "bmi": 32.5, "glucosa": 240, "tos_seca": 1,
    },
}


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # acentos en la consola de Windows
    except AttributeError:
        pass

    for nombre, paciente in PACIENTES_DEMO.items():
        resultado = evaluar_paciente_hibrido(paciente)
        print(generar_reporte(paciente, resultado, nombre))
        print()


if __name__ == "__main__":
    main()
