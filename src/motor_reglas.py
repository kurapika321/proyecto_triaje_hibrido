"""
Módulo 1 — Motor de Conocimiento Experto (componente simbólico del sistema híbrido).

QUÉ HACE:
    1. Carga la base de conocimiento (reglas IF-THEN) desde reglas/reglas_experto.json
       y la VALIDA antes de usarla.
    2. Evalúa un paciente (diccionario) contra todas las reglas: una regla se
       "dispara" cuando TODAS sus condiciones se cumplen (AND lógico).
    3. Evalúa un dataset completo y agrega columnas con el resultado.

POR QUÉ ASÍ:
    - Las reglas viven en un JSON y no en el código: el experto puede modificarlas
      sin tocar Python (separación entre conocimiento y motor de inferencia).
    - Los operadores se resuelven con un diccionario que apunta a funciones del
      módulo `operator`. NUNCA usamos eval(): eval ejecutaría cualquier texto como
      código Python, lo que sería un riesgo de seguridad y difícil de depurar.

Uso:
    python src/motor_reglas.py
"""

import json
import math
import operator
import sys
import warnings
from collections import Counter
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------- #
# Constantes
# --------------------------------------------------------------------------- #
# Rutas calculadas a partir de la ubicación de este archivo, para que el script
# funcione sin importar desde qué carpeta se ejecute.
RAIZ = Path(__file__).resolve().parent.parent
RUTA_REGLAS = RAIZ / "reglas" / "reglas_experto.json"
RUTA_DATASET = RAIZ / "data" / "dataset_clinico.csv"
RUTA_SALIDA = RAIZ / "resultados" / "salida_reglas.csv"

# Las ÚNICAS variables que una regla puede usar (nombres exactos del dataset).
VARIABLES_PERMITIDAS = (
    "fiebre",
    "edad",
    "presion_sistolica",
    "presion_diastolica",
    "bmi",
    "glucosa",
    "tos_seca",
)
# tos_seca es booleana; las demás son numéricas. Se tratan distinto al validar
# y al convertir los valores del paciente.
VARIABLES_BOOLEANAS = {"tos_seca"}

# Diccionario de operadores: el texto del JSON se traduce a una función segura.
# Ejemplo: OPERADORES[">"](39.0, 38.5) equivale a 39.0 > 38.5 -> True
OPERADORES = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
}
# Con un booleano solo tiene sentido preguntar igualdad/desigualdad
# ("tos_seca > True" no significa nada clínicamente).
OPERADORES_BOOLEANOS = {"==", "!="}

CAMPOS_REGLA = ("id", "descripcion", "condiciones", "conclusion", "confianza")
CAMPOS_CONDICION = ("variable", "operador", "valor")

# Conclusiones que NO representan riesgo. Sirven para que "paciente_estable"
# no cuente como alarma al calcular confianza_max.
CONCLUSIONES_SIN_RIESGO = {"paciente_estable"}

# Textos aceptados para tos_seca cuando llega como cadena (p. ej. desde un CSV).
TEXTOS_VERDADERO = {"true", "1", "si", "sí", "yes", "verdadero"}
TEXTOS_FALSO = {"false", "0", "no", "falso"}


class ErrorBaseConocimiento(ValueError):
    """Error lanzado cuando el JSON de reglas no cumple la estructura esperada."""


# --------------------------------------------------------------------------- #
# 1. Carga y validación de la base de conocimiento
# --------------------------------------------------------------------------- #
def _validar_condicion(id_regla: str, i: int, condicion) -> None:
    """Revisa una condición individual. Lanza ErrorBaseConocimiento si está mal."""
    lugar = f"Regla {id_regla}, condición #{i + 1}"

    if not isinstance(condicion, dict):
        raise ErrorBaseConocimiento(f"{lugar}: debe ser un objeto JSON.")
    faltantes = [c for c in CAMPOS_CONDICION if c not in condicion]
    if faltantes:
        raise ErrorBaseConocimiento(f"{lugar}: faltan los campos {faltantes}.")

    variable = condicion["variable"]
    operador_txt = condicion["operador"]
    valor = condicion["valor"]

    # La variable debe ser una de las 7 del dataset; así se detectan errores de
    # dedo como "presion_sistólica" o "temperatura" ANTES de evaluar pacientes.
    if variable not in VARIABLES_PERMITIDAS:
        raise ErrorBaseConocimiento(
            f"{lugar}: variable '{variable}' no permitida. "
            f"Usa una de {list(VARIABLES_PERMITIDAS)}."
        )
    if operador_txt not in OPERADORES:
        raise ErrorBaseConocimiento(
            f"{lugar}: operador '{operador_txt}' no válido. "
            f"Usa uno de {list(OPERADORES)}."
        )

    # El tipo del valor debe corresponder al tipo de la variable.
    # Ojo: en Python bool es subclase de int, por eso se excluye explícitamente.
    if variable in VARIABLES_BOOLEANAS:
        if not isinstance(valor, bool):
            raise ErrorBaseConocimiento(f"{lugar}: '{variable}' requiere valor true/false.")
        if operador_txt not in OPERADORES_BOOLEANOS:
            raise ErrorBaseConocimiento(
                f"{lugar}: con '{variable}' solo se permiten {sorted(OPERADORES_BOOLEANOS)}."
            )
    elif isinstance(valor, bool) or not isinstance(valor, (int, float)):
        raise ErrorBaseConocimiento(f"{lugar}: '{variable}' requiere un valor numérico.")


def _validar_regla(regla) -> None:
    """Revisa los campos obligatorios, la confianza y las condiciones de una regla."""
    if not isinstance(regla, dict):
        raise ErrorBaseConocimiento("Cada regla debe ser un objeto JSON.")

    id_regla = regla.get("id", "<sin id>")
    faltantes = [c for c in CAMPOS_REGLA if c not in regla]
    if faltantes:
        raise ErrorBaseConocimiento(f"Regla {id_regla}: faltan los campos {faltantes}.")

    # La confianza es un grado de certeza del experto: debe estar en [0, 1].
    confianza = regla["confianza"]
    if isinstance(confianza, bool) or not isinstance(confianza, (int, float)):
        raise ErrorBaseConocimiento(f"Regla {id_regla}: la confianza debe ser numérica.")
    if not 0.0 <= confianza <= 1.0:
        raise ErrorBaseConocimiento(
            f"Regla {id_regla}: confianza {confianza} fuera del rango [0, 1]."
        )

    condiciones = regla["condiciones"]
    if not isinstance(condiciones, list) or not condiciones:
        raise ErrorBaseConocimiento(
            f"Regla {id_regla}: 'condiciones' debe ser una lista no vacía."
        )
    for i, condicion in enumerate(condiciones):
        _validar_condicion(id_regla, i, condicion)


def cargar_reglas(ruta=RUTA_REGLAS) -> list:
    """
    Carga el JSON de reglas, lo valida completo y devuelve la lista de reglas.

    Se valida TODO al inicio ("fallar rápido"): es mejor que el sistema se niegue
    a arrancar con un mensaje claro a que dé un triaje equivocado en silencio.
    """
    ruta = Path(ruta)
    try:
        with open(ruta, encoding="utf-8") as archivo:
            base = json.load(archivo)
    except FileNotFoundError as error:
        raise ErrorBaseConocimiento(f"No existe el archivo de reglas: {ruta}") from error
    except json.JSONDecodeError as error:
        raise ErrorBaseConocimiento(f"JSON mal formado en {ruta}: {error}") from error

    # Estructura de primer nivel: {"sistema": ..., "reglas": [...]}
    if not isinstance(base, dict) or "sistema" not in base or "reglas" not in base:
        raise ErrorBaseConocimiento("El JSON debe tener las claves 'sistema' y 'reglas'.")
    reglas = base["reglas"]
    if not isinstance(reglas, list) or not reglas:
        raise ErrorBaseConocimiento("'reglas' debe ser una lista no vacía.")

    for regla in reglas:
        _validar_regla(regla)

    # Los ids deben ser únicos: si se repiten, los conteos y reportes se mezclan.
    repetidos = [i for i, n in Counter(r["id"] for r in reglas).items() if n > 1]
    if repetidos:
        raise ErrorBaseConocimiento(f"Ids de regla repetidos: {repetidos}.")

    return reglas


# --------------------------------------------------------------------------- #
# 2. Inferencia sobre un paciente
# --------------------------------------------------------------------------- #
def _es_faltante(valor) -> bool:
    """Un dato falta si no viene, es None o es NaN (celda vacía en pandas)."""
    if valor is None:
        return True
    try:
        return isinstance(valor, float) and math.isnan(valor)
    except TypeError:
        return False


def _convertir_valor(variable: str, valor):
    """
    Normaliza el valor del paciente al tipo que espera la regla.

    POR QUÉ: los datos llegan de fuentes distintas. tos_seca puede venir como
    True, 1, numpy.bool_ o la cadena "True" (al leer un CSV). Sin normalizar,
    "True" == True daría False y la regla R01 nunca se dispararía.
    Lanza ValueError si el valor no se puede interpretar.
    """
    if variable in VARIABLES_BOOLEANAS:
        if isinstance(valor, str):
            texto = valor.strip().lower()
            if texto in TEXTOS_VERDADERO:
                return True
            if texto in TEXTOS_FALSO:
                return False
            raise ValueError(f"texto '{valor}' no interpretable como booleano")
        # bool, numpy.bool_, 0/1 enteros o flotantes
        if valor in (0, 1):
            return bool(valor)
        raise ValueError(f"valor '{valor}' no interpretable como booleano")
    # Variables numéricas: float acepta int, float, numpy y textos como "38.6".
    return float(valor)


def _evaluar_condicion(paciente: dict, condicion: dict, id_regla: str) -> bool:
    """
    Devuelve True si el paciente cumple la condición.

    Si el dato falta o es inválido, la condición se considera NO cumplida y se
    emite una advertencia: en triaje no debemos inventar datos ni detener el
    sistema completo (KeyError) por un paciente incompleto.
    """
    variable = condicion["variable"]
    valor_paciente = paciente.get(variable)  # .get() evita el KeyError

    if _es_faltante(valor_paciente):
        warnings.warn(
            f"Regla {id_regla}: falta la variable '{variable}' en el paciente; "
            "la regla no se dispara.",
            UserWarning,
            stacklevel=3,
        )
        return False

    try:
        valor_paciente = _convertir_valor(variable, valor_paciente)
    except (TypeError, ValueError) as error:
        warnings.warn(
            f"Regla {id_regla}: valor inválido en '{variable}' ({error}); "
            "la regla no se dispara.",
            UserWarning,
            stacklevel=3,
        )
        return False

    funcion = OPERADORES[condicion["operador"]]
    return funcion(valor_paciente, condicion["valor"])


def evaluar_paciente(paciente: dict, reglas) -> list:
    """
    Aplica todas las reglas a un paciente.

    Devuelve la lista de diagnósticos disparados
    [{id, conclusion, confianza, descripcion}] ordenada de MAYOR a MENOR confianza
    (en empate, por id), para que el primero sea el diagnóstico principal.
    """
    # Se acepta también el JSON completo {"sistema", "reglas"} por comodidad.
    if isinstance(reglas, dict):
        reglas = reglas["reglas"]

    disparados = []
    for regla in reglas:
        # all() implementa el AND: basta con que una condición falle para que la
        # regla no se dispare. Se usa una lista (no un generador) para revisar
        # TODAS las condiciones y así advertir de todos los datos faltantes.
        cumple = all([_evaluar_condicion(paciente, c, regla["id"]) for c in regla["condiciones"]])
        if cumple:
            disparados.append(
                {
                    "id": regla["id"],
                    "conclusion": regla["conclusion"],
                    "confianza": regla["confianza"],
                    "descripcion": regla["descripcion"],
                }
            )

    disparados.sort(key=lambda d: (-d["confianza"], d["id"]))
    return disparados


# --------------------------------------------------------------------------- #
# 3. Inferencia sobre un dataset completo
# --------------------------------------------------------------------------- #
def evaluar_dataset(df: pd.DataFrame, reglas=None) -> pd.DataFrame:
    """
    Evalúa cada fila del DataFrame y devuelve una COPIA con tres columnas extra:

    - reglas_disparadas:    ids separados por coma (ej. "R03,R01"), "" si ninguna.
    - diagnostico_principal: conclusión de la regla de mayor confianza,
                             o "sin_regla" si no se dispara ninguna.
    - confianza_max:        mayor confianza entre las reglas de RIESGO disparadas;
                            0.0 si no se dispara ninguna regla de riesgo.

    POR QUÉ confianza_max excluye "paciente_estable": esta columna se usa como la
    "alarma" del experto en la fusión híbrida (Sprint 2). Un paciente estable no
    debe sumar riesgo aunque su regla tenga confianza 0.70.
    """
    if reglas is None:
        reglas = cargar_reglas()

    ids, principales, confianzas = [], [], []
    for paciente in df.to_dict(orient="records"):
        resultado = evaluar_paciente(paciente, reglas)
        ids.append(",".join(d["id"] for d in resultado))
        principales.append(resultado[0]["conclusion"] if resultado else "sin_regla")
        de_riesgo = [d["confianza"] for d in resultado
                     if d["conclusion"] not in CONCLUSIONES_SIN_RIESGO]
        confianzas.append(max(de_riesgo, default=0.0))

    salida = df.copy()  # no se modifica el DataFrame original del usuario
    salida["reglas_disparadas"] = ids
    salida["diagnostico_principal"] = principales
    salida["confianza_max"] = confianzas
    return salida


# --------------------------------------------------------------------------- #
# 4. Ejecución directa: reporte sobre todo el dataset
# --------------------------------------------------------------------------- #
def main() -> None:
    # En la consola de Windows los acentos pueden verse mal; forzamos UTF-8.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    reglas = cargar_reglas()
    df = pd.read_csv(RUTA_DATASET)
    resultado = evaluar_dataset(df, reglas)

    # a) Cuántas veces se disparó cada regla (incluye las que dieron 0).
    conteo = Counter(
        id_regla
        for fila in resultado["reglas_disparadas"]
        if fila
        for id_regla in fila.split(",")
    )
    print(f"Base de conocimiento: {len(reglas)} reglas | Pacientes: {len(df)}\n")
    print("Disparos por regla:")
    for regla in reglas:
        n = conteo.get(regla["id"], 0)
        aviso = "   <-- NUNCA SE DISPARÓ" if n == 0 else ""
        print(f"  {regla['id']}  {regla['conclusion']:<33} {n:>4}  ({n / len(df):6.1%}){aviso}")

    # b) Porcentaje de pacientes con al menos una regla (cualquiera / de riesgo).
    con_alguna = (resultado["reglas_disparadas"] != "").mean()
    con_riesgo = (resultado["confianza_max"] > 0).mean()
    print(f"\nPacientes con al menos una regla:            {con_alguna:.1%}")
    print(f"Pacientes con al menos una regla de RIESGO:  {con_riesgo:.1%}")

    # c) Tabla cruzada: ¿la alarma del experto coincide con la etiqueta real?
    if "riesgo" in resultado.columns:
        tabla = pd.crosstab(
            resultado["confianza_max"] > 0,
            resultado["riesgo"],
            rownames=["alarma_reglas (confianza_max>0)"],
            colnames=["riesgo"],
            margins=True,
            margins_name="Total",
        )
        print("\nTabla cruzada alarma de reglas vs. riesgo real:")
        print(tabla)

    RUTA_SALIDA.parent.mkdir(parents=True, exist_ok=True)
    resultado.to_csv(RUTA_SALIDA, index=False)
    print(f"\nSalida guardada en {RUTA_SALIDA}")


if __name__ == "__main__":
    main()
