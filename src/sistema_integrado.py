"""
Sistema integrado multimodal: combina los 4 módulos del proyecto en una sola evaluación.

    Módulo 1  Motor de reglas (motor_reglas.py)        -> reglas disparadas con su confianza
    Módulo 2  Modelo supervisado + fusión híbrida       -> prob_ml y nivel VERDE / AMARILLA / ROJA
              (fusion_hibrida.py)
    Módulo 3  K-Means (resultados/kmeans.joblib)        -> perfil clínico del paciente
              Q-Learning (resultados/q_table.npy)       -> acción recomendada por el agente
    Módulo 4  CNN de radiografías (cnn_radiografia.py)  -> prob_neumonia de la imagen

POR QUÉ INTEGRAR:
    Cada módulo ve una parte distinta del paciente: las reglas codifican criterios clínicos
    explícitos, el modelo supervisado aprende patrones de los signos vitales, el K-Means da
    contexto (a qué grupo de pacientes se parece), el agente RL traduce el riesgo en una
    acción considerando la saturación del hospital y la CNN aporta la evidencia de la
    IMAGEN, que ningún otro módulo ve.

LÓGICA DE INTEGRACIÓN CON LA IMAGEN (Módulo 4):
    Se compara la CNN (neumonía si prob >= 0.5) con la regla R01 (sospecha de infección
    respiratoria: fiebre > 38.5 Y tos seca), porque ambas evalúan lo mismo: si hay una
    infección pulmonar.

    | CNN        | R01          | Resultado                                                     |
    |------------|--------------|---------------------------------------------------------------|
    | neumonía   | se dispara   | EVIDENCIA CONVERGENTE: refuerza la alerta (nivel ROJA)        |
    | neumonía   | no           | DISCREPANCIA: requiere revisión médica; sube VERDE a AMARILLA |
    | normal     | se dispara   | DISCREPANCIA: requiere revisión médica; el nivel NO baja      |
    | normal     | no           | Concordante: no cambia el nivel                               |

    Reglas de seguridad:
      1. La imagen NUNCA baja el nivel; en particular, nunca lleva a VERDE por sí sola.
         Una radiografía normal no descarta una infección que ya muestran los signos
         clínicos (puede ser temprana o no verse a 64 x 64 píxeles).
      2. Una imagen con neumonía sí puede SUBIR el nivel. Mandar a casa a un paciente con
         una placa sugestiva de neumonía sería un Falso Negativo, el error más grave.
      3. Si la probabilidad está entre 0.4 y 0.6, la imagen se reporta como
         INDETERMINADA: se informa, pero no se usa para subir el nivel.

ACCIÓN DEL AGENTE RL:
    El estado del MDP es (riesgo, saturación). El riesgo sale del nivel de la FUSIÓN
    (VERDE -> bajo, AMARILLA -> medio, ROJA -> alto), como se pidió. Si la integración con
    la imagen cambia el nivel, también se reporta la acción para el nivel final, y la
    recomendación final usa esta última.

IMAGEN FALTANTE O NO DISPONIBLE:
    - Si la ruta de la imagen NO existe, se lanza ErrorImagen con un mensaje claro: es
      un error del usuario (ruta mal escrita) y no debe pasar en silencio.
    - Si imagen=None, o si la imagen existe pero la CNN no la puede evaluar (sin PyTorch
      solo hay predicciones precalculadas para data/demo/), el sistema evalúa los otros
      3 módulos y lo AVISA en el reporte. Nunca inventa una probabilidad.

AVISO: prototipo académico de apoyo a la decisión; no es un diagnóstico médico.
"""

import sys
import textwrap
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cnn_radiografia import predecir_imagen  # noqa: E402
from fusion_hibrida import AMARILLA, ROJA, VERDE, W_DEFECTO, evaluar_paciente_hibrido  # noqa: E402
from motor_reglas import VARIABLES_PERMITIDAS, _convertir_valor  # noqa: E402
from q_learning_triaje import ACCIONES, NIVELES, SATURACIONES, codificar_estado  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
RUTA_KMEANS = RAIZ / "resultados" / "kmeans.joblib"
RUTA_Q_TABLE = RAIZ / "resultados" / "q_table.npy"

UMBRAL_CNN = 0.5                    # neumonía si prob_neumonia >= 0.5
ZONA_INDETERMINADA = (0.4, 0.6)     # imagen dudosa: se informa, no sube el nivel
REGLA_RESPIRATORIA = "R01"          # sospecha_infeccion_respiratoria

# Orden de gravedad para comparar niveles: la integración solo puede SUBIR el nivel.
ORDEN_NIVEL = {VERDE: 0, AMARILLA: 1, ROJA: 2}
NIVEL_A_RIESGO = {VERDE: "bajo", AMARILLA: "medio", ROJA: "alto"}

AVISO = ("AVISO: prototipo académico de apoyo a la decisión clínica. NO es un diagnóstico "
         "médico; toda decisión debe tomarla personal de salud calificado.")


class ErrorImagen(FileNotFoundError):
    """La ruta de la radiografía no existe."""


@dataclass
class ResultadoImagen:
    disponible: bool
    prob_neumonia: float = None
    clase: str = None
    origen: str = None
    interpretacion: str = None     # "neumonía", "normal" o "indeterminada"
    aviso: str = None


# --------------------------------------------------------------------------- #
# Carga de artefactos (una sola vez)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=None)
def _cargar_kmeans(ruta=RUTA_KMEANS):
    return joblib.load(ruta)


@lru_cache(maxsize=None)
def _cargar_q_table(ruta=RUTA_Q_TABLE):
    return np.load(ruta)


# --------------------------------------------------------------------------- #
# Módulo 3: perfil (K-Means) y acción del agente (Q-Learning)
# --------------------------------------------------------------------------- #
def asignar_cluster(paciente: dict) -> dict:
    """Clúster K-Means del paciente, escalado con el MISMO scaler del entrenamiento."""
    paquete = _cargar_kmeans()
    fila = {v: _convertir_valor(v, paciente[v]) for v in paquete["variables"]}
    fila["tos_seca"] = int(fila["tos_seca"])  # el K-Means se entrenó con tos_seca 0/1
    x = pd.DataFrame([fila], columns=paquete["variables"])
    cluster = int(paquete["modelo"].predict(paquete["scaler"].transform(x))[0])
    return {"cluster": cluster, "nombre": paquete["nombres_clusters"][cluster]}


def accion_agente(nivel: str, saturacion: str = "baja") -> dict:
    """Acción de la política Q-Learning (greedy) para el estado (riesgo, saturación)."""
    if saturacion not in SATURACIONES:
        raise ValueError(f"saturacion debe ser una de {SATURACIONES}; se recibió '{saturacion}'.")
    riesgo = NIVEL_A_RIESGO[nivel]
    estado = codificar_estado(NIVELES.index(riesgo), SATURACIONES.index(saturacion))
    q = _cargar_q_table()[estado]
    return {"riesgo": riesgo, "saturacion": saturacion, "accion": ACCIONES[int(np.argmax(q))],
            "q_valores": {a: round(float(v), 2) for a, v in zip(ACCIONES, q)}}


# --------------------------------------------------------------------------- #
# Módulo 4: imagen
# --------------------------------------------------------------------------- #
def evaluar_imagen(imagen) -> ResultadoImagen:
    """Evalúa la radiografía con la CNN; ver al inicio del archivo cómo se tratan los fallos."""
    if imagen is None:
        return ResultadoImagen(False, aviso="No se proporcionó radiografía.")
    ruta = Path(imagen)
    if not ruta.exists():
        raise ErrorImagen(f"No existe la imagen '{imagen}'. Revisa la ruta "
                          f"(las imágenes de demo están en {RAIZ / 'data' / 'demo'}).")
    try:
        r = predecir_imagen(ruta)
    except RuntimeError as error:  # sin PyTorch y sin predicción precalculada
        return ResultadoImagen(False, aviso=f"La CNN no pudo evaluar '{ruta.name}': {error}")

    p = r["prob_neumonia"]
    if ZONA_INDETERMINADA[0] <= p < ZONA_INDETERMINADA[1]:
        interpretacion = "indeterminada"
    else:
        interpretacion = "neumonía" if p >= UMBRAL_CNN else "normal"
    return ResultadoImagen(True, p, r["clase"], r["origen"], interpretacion)


def integrar_imagen(nivel_fusion: str, reglas: list, img: ResultadoImagen) -> dict:
    """Aplica la tabla de integración CNN vs. R01. Devuelve el nivel final y las notas."""
    nivel, notas = nivel_fusion, []
    if not img.disponible:
        notas.append("Sin evidencia de imagen: decisión basada en los Módulos 1 a 3.")
        return {"nivel": nivel, "concordancia": "sin imagen", "notas": notas}

    r01 = REGLA_RESPIRATORIA in reglas
    if img.interpretacion == "indeterminada":
        concordancia = "imagen indeterminada"
        notas.append(f"Imagen indeterminada (P = {img.prob_neumonia:.3f}, cerca de 0.5): "
                     "no se usa para modificar el nivel; conviene repetir o revisar la placa.")
        if r01:
            notas.append("R01 sugiere infección respiratoria: requiere revisión médica de la placa.")
    elif img.interpretacion == "neumonía" and r01:
        concordancia = "evidencia convergente"
        nivel = ROJA
        notas.append("EVIDENCIA CONVERGENTE: la CNN detecta neumonía y la regla R01 "
                     "(fiebre > 38.5 y tos seca) sospecha infección respiratoria. Se refuerza "
                     f"la alerta a ROJA (nivel de la fusión: {nivel_fusion.split(' -')[0]}).")
    elif img.interpretacion == "neumonía":
        concordancia = "discrepancia"
        if ORDEN_NIVEL[nivel] < ORDEN_NIVEL[AMARILLA]:
            nivel = AMARILLA
            notas.append("La imagen sugiere neumonía: el nivel sube de VERDE a AMARILLA "
                         "(no se envía a casa a un paciente con placa sugestiva).")
        notas.append("DISCREPANCIA: requiere revisión médica. La CNN detecta neumonía, pero "
                     "los signos clínicos no cumplen R01.")
    elif r01:
        concordancia = "discrepancia"
        notas.append("DISCREPANCIA: requiere revisión médica. R01 sospecha infección "
                     "respiratoria, pero la CNN ve la placa normal. El nivel NO baja: una "
                     "placa normal no descarta una infección temprana.")
    else:
        concordancia = "concordante"
        notas.append("Imagen y reglas concordantes: sin signos de neumonía.")
    return {"nivel": nivel, "concordancia": concordancia, "notas": notas}


# --------------------------------------------------------------------------- #
# Evaluación completa
# --------------------------------------------------------------------------- #
RECOMENDACIONES = {
    "alta_casa": "Alta a domicilio con indicaciones de alarma y seguimiento ambulatorio.",
    "observacion": "Observación en urgencias con reevaluación de signos vitales.",
    "urgencia_inmediata": "Atención médica INMEDIATA en el área de urgencias.",
}


def evaluar_paciente_completo(datos_tabulares: dict, imagen=None, saturacion: str = "baja",
                              w: float = W_DEFECTO) -> dict:
    """
    Evalúa un paciente con los 4 módulos.

    datos_tabulares: dict con las 7 variables exactas del dataset.
    imagen:          ruta a la radiografía (o None para evaluar sin imagen).
    saturacion:      "baja" (default) o "alta"; estado del hospital para el agente RL.
    Lanza ErrorImagen si la ruta de la imagen no existe y ValueError si faltan datos.
    """
    faltantes = [v for v in VARIABLES_PERMITIDAS if datos_tabulares.get(v) is None]
    if faltantes:
        raise ValueError(f"Faltan variables del paciente: {faltantes}.")

    img = evaluar_imagen(imagen)                                   # Módulo 4 (falla primero)
    fusion = evaluar_paciente_hibrido(datos_tabulares, w=w)        # Módulos 1 y 2
    perfil = asignar_cluster(datos_tabulares)                      # Módulo 3a
    agente_fusion = accion_agente(fusion["nivel_alerta"], saturacion)  # Módulo 3b
    integracion = integrar_imagen(fusion["nivel_alerta"], fusion["reglas_disparadas"], img)

    nivel_final = integracion["nivel"]
    agente_final = (agente_fusion if nivel_final == fusion["nivel_alerta"]
                    else accion_agente(nivel_final, saturacion))

    return {
        "paciente": dict(datos_tabulares),
        "reglas": fusion["diagnosticos"],
        "reglas_disparadas": fusion["reglas_disparadas"],
        "prob_ml": fusion["prob_ml"],
        "confianza_reglas": fusion["confianza_reglas"],
        "puntuacion_fusion": fusion["puntuacion_fusion"],
        "override": fusion["override"],
        "nivel_fusion": fusion["nivel_alerta"],
        "cluster": perfil,
        "agente": agente_fusion,
        "agente_final": agente_final,
        "imagen": {"ruta": None if imagen is None else str(imagen), **img.__dict__},
        "concordancia": integracion["concordancia"],
        "notas_integracion": integracion["notas"],
        "nivel_final": nivel_final,
        "recomendacion": RECOMENDACIONES[agente_final["accion"]],
        "saturacion": saturacion,
        "w": w,
    }


# --------------------------------------------------------------------------- #
# Reporte de texto
# --------------------------------------------------------------------------- #
def generar_reporte(resultado: dict, nombre: str = "Paciente") -> str:
    """Reporte legible para la demo en vivo."""
    p, img = resultado["paciente"], resultado["imagen"]
    tos = "sí" if _convertir_valor("tos_seca", p["tos_seca"]) else "no"
    ancho = 74
    linea, sub = "=" * ancho, "-" * ancho
    out = [
        linea,
        f"  SISTEMA INTELIGENTE HÍBRIDO DE TRIAJE CLÍNICO · {nombre}",
        f"  {datetime.now():%Y-%m-%d %H:%M} · saturación del hospital: {resultado['saturacion']}",
        linea,
        "  SIGNOS VITALES",
        f"    Fiebre {p['fiebre']:g} °C | Edad {p['edad']:g} años | "
        f"PA {p['presion_sistolica']:g}/{p['presion_diastolica']:g} mmHg",
        f"    IMC {p['bmi']:g} kg/m² | Glucosa {p['glucosa']:g} mg/dL | Tos seca: {tos}",
        sub,
        f"  [M1] REGLAS DEL EXPERTO ({len(resultado['reglas'])} disparada(s))",
    ]
    if not resultado["reglas"]:
        out.append("    Ninguna regla disparada.")
    for d in resultado["reglas"]:
        marca = "  << CRÍTICA" if d["confianza"] >= 0.90 and d["conclusion"] != "paciente_estable" else ""
        out.append(f"    {d['id']}  {d['conclusion']:<32} confianza {d['confianza']:.2f}{marca}")
    out += [
        f"  [M2] MODELO SUPERVISADO (SVM)   prob_ml = {resultado['prob_ml']:.3f}",
        f"       FUSIÓN  {resultado['w']:.1f}×{resultado['prob_ml']:.3f} + "
        f"{1 - resultado['w']:.1f}×{resultado['confianza_reglas']:.2f} = "
        f"{resultado['puntuacion_fusion']:.3f}"
        + ("   (override por regla crítica)" if resultado["override"] else ""),
        f"       Nivel de la fusión: {resultado['nivel_fusion']}",
        f"  [M3] PERFIL K-MEANS: clúster {resultado['cluster']['cluster']} · "
        f"{resultado['cluster']['nombre']}",
        f"       AGENTE Q-LEARNING: estado (riesgo {resultado['agente']['riesgo']}, "
        f"saturación {resultado['agente']['saturacion']}) -> {resultado['agente']['accion']}",
    ]
    if img["disponible"]:
        out.append(f"  [M4] RADIOGRAFÍA ({Path(img['ruta']).name}): P(neumonía) = "
                   f"{img['prob_neumonia']:.3f} -> {img['interpretacion'].upper()}")
        out.append(f"       Fuente: {img['origen']}")
    else:
        out += textwrap.wrap(f"[M4] RADIOGRAFÍA: no evaluada. {img['aviso']}", ancho - 2,
                             initial_indent="  ", subsequent_indent="       ")
    out += [sub, f"  INTEGRACIÓN ({resultado['concordancia']})"]
    for n in resultado["notas_integracion"]:
        out += textwrap.wrap(n, ancho - 2, initial_indent="    - ", subsequent_indent="      ")
    if resultado["agente_final"] is not resultado["agente"]:
        out.append(f"    - Acción del agente para el nivel final: {resultado['agente_final']['accion']}")
    out += [
        sub,
        f"  >>> NIVEL FINAL: {resultado['nivel_final']}",
        f"  >>> RECOMENDACIÓN: {resultado['recomendacion']}",
        linea,
        *textwrap.wrap(AVISO, ancho - 2, initial_indent="  ", subsequent_indent="  "),
        linea,
    ]
    return "\n".join(x for x in out if x != "")
