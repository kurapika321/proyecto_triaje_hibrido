"""
Generador del dataset clínico SINTÉTICO para el Sistema Inteligente Híbrido de Triaje Clínico.

Salida: data/dataset_clinico.csv

Variables (nombres exactos, no modificar):
    fiebre, edad, presion_sistolica, presion_diastolica, bmi, glucosa, tos_seca
Objetivo:
    riesgo (1 = requiere atención prioritaria, 0 = no)

Diseño para evitar fuga de información (data leakage):
    La etiqueta NO se obtiene de reglas IF-THEN. Se calcula una puntuación de
    riesgo clínico continua (logit) con términos suaves, interacciones y un
    ruido latente gaussiano; esa puntuación se convierte en probabilidad con la
    función sigmoide y la etiqueta final se SORTEA con una Bernoulli. Así, dos
    pacientes con los mismos signos pueden tener etiquetas distintas y ninguna
    regla del experto puede reproducir la etiqueta de forma exacta.

Uso:
    python src/generar_dataset.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEMILLA = 42
N_FILAS = 1000
PREVALENCIA_OBJETIVO = 0.35  # proporción esperada de la clase positiva (30–40 %)

RUTA_SALIDA = Path(__file__).resolve().parent.parent / "data" / "dataset_clinico.csv"
COLUMNAS = [
    "fiebre",
    "edad",
    "presion_sistolica",
    "presion_diastolica",
    "bmi",
    "glucosa",
    "tos_seca",
    "riesgo",
]


def sigmoide(z: np.ndarray) -> np.ndarray:
    """Convierte una puntuación (logit) en probabilidad entre 0 y 1."""
    return 1.0 / (1.0 + np.exp(-z))


def generar_variables(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Genera las 7 variables clínicas con rangos y correlaciones realistas."""
    # Edad: 1–95 años, distribución uniforme entera.
    edad = rng.integers(1, 96, size=n)

    # Fiebre (°C): mayoría normotérmica y ~30 % con cuadro febril.
    febril = rng.random(n) < 0.30
    fiebre = rng.normal(36.8, 0.35, size=n) + febril * rng.gamma(2.0, 0.8, size=n)
    fiebre = np.clip(fiebre, 35.5, 41.0).round(1)

    # Presión sistólica (mmHg): aumenta con la edad.
    sistolica = rng.normal(108 + 0.45 * edad, 17, size=n)
    sistolica = np.clip(sistolica, 85, 200).round().astype(int)

    # Presión diastólica (mmHg): correlacionada con la sistólica y SIEMPRE menor.
    diastolica = 0.55 * sistolica + rng.normal(10, 7, size=n)
    diastolica = np.minimum(diastolica, sistolica - 15)  # garantiza PAD < PAS
    diastolica = np.clip(diastolica, 50, 120).round().astype(int)

    # IMC (kg/m²): menor en niños, mayor variabilidad en adultos.
    bmi = np.where(
        edad < 15,
        rng.normal(18, 2.5, size=n),
        rng.normal(27, 5.5, size=n),
    )
    bmi = np.clip(bmi, 15, 45).round(1)

    # Glucosa (mg/dL): relacionada con IMC y edad; ~15 % con hiperglucemia.
    hiperglucemia = rng.random(n) < 0.15
    glucosa = (
        rng.normal(92, 14, size=n)
        + 1.2 * (bmi - 25)
        + 0.15 * edad
        + hiperglucemia * rng.gamma(2.0, 45, size=n)
    )
    glucosa = np.clip(glucosa, 60, 350).round().astype(int)

    # Tos seca (booleano): más probable si hay fiebre.
    p_tos = 0.12 + 0.40 * sigmoide(3.0 * (fiebre - 37.8))
    tos_seca = rng.random(n) < p_tos

    return pd.DataFrame(
        {
            "fiebre": fiebre,
            "edad": edad,
            "presion_sistolica": sistolica,
            "presion_diastolica": diastolica,
            "bmi": bmi,
            "glucosa": glucosa,
            "tos_seca": tos_seca,
        }
    )


def puntuacion_riesgo(df: pd.DataFrame, ruido: np.ndarray) -> np.ndarray:
    """
    Puntuación clínica continua (logit SIN intercepto).

    Combina términos suaves (no umbrales duros) para que la etiqueta no sea
    copia de ninguna regla IF-THEN del experto.
    """
    fiebre = df["fiebre"].to_numpy()
    edad = df["edad"].to_numpy()
    pas = df["presion_sistolica"].to_numpy()
    pad = df["presion_diastolica"].to_numpy()
    bmi = df["bmi"].to_numpy()
    glucosa = df["glucosa"].to_numpy()
    tos = df["tos_seca"].to_numpy().astype(float)

    z = (
        1.10 * np.logaddexp(0, 2.0 * (fiebre - 37.5)) / 2.0  # fiebre (softplus)
        + 0.035 * np.maximum(edad - 45, 0)                    # adulto mayor
        + 1.20 * np.exp(-edad / 4.0)                          # lactantes / niños pequeños
        + 0.030 * (pas - 125)                                 # hipertensión
        + 0.060 * np.logaddexp(0, 95 - pas)                   # hipotensión
        + 0.015 * (pad - 80)
        + 0.045 * (bmi - 27)
        + 0.010 * (glucosa - 110)
        + 0.50 * tos
        + 0.45 * tos * sigmoide(2.0 * (fiebre - 38.0))        # interacción tos × fiebre
        + ruido                                               # factores no observados
    )
    return z


def calibrar_intercepto(z: np.ndarray, objetivo: float) -> float:
    """Busca (bisección) el intercepto que deja la probabilidad media en el objetivo."""
    bajo, alto = -20.0, 20.0
    for _ in range(100):
        medio = (bajo + alto) / 2
        if sigmoide(z + medio).mean() < objetivo:
            bajo = medio
        else:
            alto = medio
    return (bajo + alto) / 2


def generar_dataset(semilla: int = SEMILLA, n: int = N_FILAS) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    df = generar_variables(rng, n)

    ruido = rng.normal(0, 0.8, size=n)
    z = puntuacion_riesgo(df, ruido)
    b0 = calibrar_intercepto(z, PREVALENCIA_OBJETIVO)
    prob = sigmoide(z + b0)

    # La etiqueta se SORTEA: es probabilística, no determinista.
    df["riesgo"] = (rng.random(n) < prob).astype(int)
    return df[COLUMNAS]


def main() -> None:
    df = generar_dataset()

    # Validaciones básicas de integridad.
    assert list(df.columns) == COLUMNAS
    assert (df["presion_diastolica"] < df["presion_sistolica"]).all()
    assert df.isna().sum().sum() == 0
    prevalencia = df["riesgo"].mean()
    assert 0.30 <= prevalencia <= 0.40, f"Prevalencia fuera de rango: {prevalencia:.3f}"

    RUTA_SALIDA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RUTA_SALIDA, index=False)
    print(f"Dataset guardado en {RUTA_SALIDA} — {df.shape[0]} filas, "
          f"prevalencia de riesgo = {prevalencia:.1%}")


if __name__ == "__main__":
    main()
