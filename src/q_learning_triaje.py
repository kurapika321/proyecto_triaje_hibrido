"""
Módulo 3b — Aprendizaje por Refuerzo: MDP de triaje + agente Q-Learning tabular.

QUÉ HACE:
    Define un Proceso de Decisión de Markov (MDP) sencillo para decidir, turno a turno,
    qué hacer con cada paciente que llega a urgencias, y entrena un agente de
    Q-Learning para que aprenda la política por prueba y error (sin gym: solo numpy).

POR QUÉ UN MDP:
    El triaje es una decisión SECUENCIAL: lo que hago con un paciente (por ejemplo
    mandarlo a urgencia inmediata) cambia la saturación del hospital, y esa saturación
    afecta lo que conviene hacer con los pacientes siguientes. El aprendizaje por
    refuerzo aprende esa política maximizando la recompensa acumulada.

DEFINICIÓN FORMAL (S, A, R, P, gamma):
    S (6 estados) = nivel_riesgo {bajo, medio, alto} x saturacion {baja, alta}
        Relación con el sistema híbrido del Sprint 2 (src/fusion_hibrida.py):
            VERDE    -> riesgo bajo
            AMARILLA -> riesgo medio
            ROJA     -> riesgo alto
    A (3 acciones) = alta_casa, observacion, urgencia_inmediata
    R = tabla de recompensas de más abajo (respeta las del documento del docente:
        +10 por atención oportuna y -50 por dar de alta a un paciente crítico)
    P = llega un paciente nuevo en cada paso; su riesgo se sortea con las proporciones
        reales de la fusión del Sprint 2 y la saturación cambia de forma estocástica
        según la acción tomada
    gamma = 0.9

Uso:
    python src/q_learning_triaje.py
"""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
RUTA_DATOS = RAIZ / "data" / "dataset_clinico.csv"
RUTA_Q_TABLE = RAIZ / "resultados" / "q_table.npy"

# --------------------------------------------------------------------------- #
# Espacio de estados y de acciones
# --------------------------------------------------------------------------- #
NIVELES = ["bajo", "medio", "alto"]        # índice 0, 1, 2  (VERDE, AMARILLA, ROJA)
SATURACIONES = ["baja", "alta"]            # índice 0, 1
ACCIONES = ["alta_casa", "observacion", "urgencia_inmediata"]

BAJO, MEDIO, ALTO = 0, 1, 2
ALTA_CASA, OBSERVACION, URGENCIA = 0, 1, 2

N_ESTADOS = len(NIVELES) * len(SATURACIONES)   # 6
N_ACCIONES = len(ACCIONES)                     # 3

# Semilla única: cualquier integrante obtiene exactamente los mismos resultados.
SEMILLA = 42


def codificar_estado(nivel: int, saturacion: int) -> int:
    """(nivel, saturacion) -> índice de fila de la Q-table (0..5)."""
    return nivel * len(SATURACIONES) + saturacion


def decodificar_estado(estado: int) -> tuple:
    """Índice de fila de la Q-table -> (nivel, saturacion)."""
    return divmod(estado, len(SATURACIONES))


def nombre_estado(estado: int) -> str:
    nivel, sat = decodificar_estado(estado)
    return f"riesgo {NIVELES[nivel]} / saturación {SATURACIONES[sat]}"


# --------------------------------------------------------------------------- #
# Tabla de recompensas
# --------------------------------------------------------------------------- #
# Filas = nivel de riesgo del paciente; columnas = acción tomada.
#                         alta_casa  observacion  urgencia_inmediata
RECOMPENSAS_BASE = np.array([
    [+10,  -2,  -5],   # riesgo BAJO : alta_casa es lo adecuado (+10);
                       #               observar gasta un poco (-2); urgencia desperdicia (-5)
    [-20, +10,  -2],   # riesgo MEDIO: observacion es lo adecuado (+10);
                       #               dar el alta es peligroso (-20); urgencia exagera (-2)
    [-50, -10, +10],   # riesgo ALTO : urgencia es lo adecuado (+10);
                       #               observar retrasa la atención (-10);
                       #               dar el alta a un crítico es el peor error (-50)
], dtype=float)

# Penalización extra: mandar a urgencia a alguien que NO es de riesgo alto cuando el
# hospital ya está saturado le quita el lugar a un paciente que sí lo necesita.
PENAL_URGENCIA_SATURADA = -5.0

# Valor de la penalización por alta a un crítico (documento del docente: -50).
PENAL_ALTA_RIESGO_ALTO = -50.0

# Probabilidad de que la saturación del SIGUIENTE paso sea "alta", según la
# saturación actual (fila) y la acción tomada (columna). Supuestos del modelo:
# urgencia_inmediata ocupa camas y consultorios (sube la probabilidad de saturación) y
# alta_casa libera espacio (la baja). Si ya estaba saturado, la saturación persiste más.
#                       alta_casa  observacion  urgencia_inmediata
P_SATURACION_ALTA = np.array([
    [0.05, 0.30, 0.55],   # saturación actual BAJA
    [0.30, 0.55, 0.85],   # saturación actual ALTA
])


def recompensa(nivel: int, accion: int, saturacion: int,
               penal_alta_riesgo_alto: float = PENAL_ALTA_RIESGO_ALTO) -> float:
    """
    Recompensa inmediata r(s, a) por atender a un paciente de `nivel` de riesgo con
    la acción `accion` cuando el hospital tiene `saturacion`.
    """
    r = RECOMPENSAS_BASE[nivel, accion]
    # Sensibilidad: permite cambiar el -50 del alta a un crítico (ver notebook 04).
    if nivel == ALTO and accion == ALTA_CASA:
        r = penal_alta_riesgo_alto
    # Penalización extra por saturación (no aplica a pacientes de riesgo alto).
    if accion == URGENCIA and saturacion == 1 and nivel != ALTO:
        r += PENAL_URGENCIA_SATURADA
    return float(r)


# --------------------------------------------------------------------------- #
# Proporciones reales de pacientes por nivel
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=None)
def proporciones_niveles_fusion(ruta_datos: Path = RUTA_DATOS) -> tuple:
    """
    Proporción de pacientes en cada nivel (bajo, medio, alto) según la FUSIÓN del
    Sprint 2 aplicada a todo el dataset: VERDE -> bajo, AMARILLA -> medio, ROJA -> alto.

    POR QUÉ la fusión y no la columna `riesgo` del CSV: `riesgo` solo tiene 2 clases
    (0/1) y el MDP necesita 3 niveles; la fusión ya los produce. Se usa el dataset
    completo (los 1000 pacientes) para estimar la mezcla de pacientes que llega al
    hospital; no se entrena ningún modelo con ellos, solo se cuenta.
    """
    import pandas as pd  # import local: el entorno de RL no lo necesita para correr
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fusion_hibrida import evaluar_lote_hibrido  # noqa: E402

    df = pd.read_csv(ruta_datos)
    niveles = evaluar_lote_hibrido(df)["nivel_alerta"].str.split(" ").str[0]
    mapa = {"VERDE": BAJO, "AMARILLA": MEDIO, "ROJA": ALTO}
    conteo = niveles.map(mapa).value_counts(normalize=True)
    return tuple(float(conteo.get(i, 0.0)) for i in (BAJO, MEDIO, ALTO))


# --------------------------------------------------------------------------- #
# Entorno
# --------------------------------------------------------------------------- #
class EntornoTriaje:
    """
    Entorno propio (sin gym). Cada paso llega un paciente nuevo; el agente elige una
    acción, recibe una recompensa y el entorno pasa al estado del siguiente paciente.
    Un episodio = un turno de `pacientes_por_turno` pacientes.
    """

    def __init__(self, p_niveles=None, semilla: int = SEMILLA,
                 pacientes_por_turno: int = 50,
                 penal_alta_riesgo_alto: float = PENAL_ALTA_RIESGO_ALTO):
        p = np.asarray(p_niveles if p_niveles is not None else proporciones_niveles_fusion(),
                       dtype=float)
        if p.shape != (3,) or not np.isclose(p.sum(), 1.0):
            raise ValueError(f"p_niveles debe sumar 1 y tener 3 valores; se recibió {p}.")
        self.p_niveles = p
        self.pacientes_por_turno = pacientes_por_turno
        self.penal_alta_riesgo_alto = penal_alta_riesgo_alto
        self.rng = np.random.default_rng(semilla)
        self.estado = None
        self.paso_actual = 0

    def reiniciar(self) -> int:
        """Empieza un turno nuevo: hospital sin saturación y primer paciente sorteado."""
        self.paso_actual = 0
        nivel = int(self.rng.choice(3, p=self.p_niveles))
        self.estado = codificar_estado(nivel, 0)
        return self.estado

    def paso(self, accion: int) -> tuple:
        """
        Aplica la acción al paciente actual y devuelve (estado_siguiente, recompensa, hecho).
        """
        nivel, sat = decodificar_estado(self.estado)
        r = recompensa(nivel, accion, sat, self.penal_alta_riesgo_alto)

        # Transición: la saturación depende de la acción (estocástica) y el riesgo del
        # siguiente paciente se sortea con las proporciones reales (no depende de la acción).
        sat_sig = int(self.rng.random() < P_SATURACION_ALTA[sat, accion])
        nivel_sig = int(self.rng.choice(3, p=self.p_niveles))
        self.estado = codificar_estado(nivel_sig, sat_sig)

        self.paso_actual += 1
        hecho = self.paso_actual >= self.pacientes_por_turno
        return self.estado, r, hecho


# --------------------------------------------------------------------------- #
# Q-Learning tabular
# --------------------------------------------------------------------------- #
def entrenar_q_learning(env: EntornoTriaje = None, episodios: int = 5000,
                        alpha: float = 0.1, gamma: float = 0.9,
                        epsilon_ini: float = 1.0, epsilon_fin: float = 0.01,
                        semilla: int = SEMILLA, episodios_snapshot: tuple = (4500,)) -> dict:
    """
    Entrena el agente. Devuelve un dict con la Q-table final, la recompensa de cada
    episodio, el epsilon usado y copias de la Q-table en `episodios_snapshot`
    (sirven para medir la convergencia).

    HIPERPARÁMETROS:
        alpha   = 0.1  tasa de aprendizaje: cuánto se corrige Q con cada experiencia;
                       pequeña porque las recompensas son ruidosas (el paciente es aleatorio).
        gamma   = 0.9  factor de descuento: qué tanto importan las recompensas futuras.
        epsilon = decae de 1.0 a 0.01: al inicio el agente EXPLORA (acciones al azar) y al
                  final EXPLOTA lo aprendido (casi siempre la mejor acción conocida).
    """
    env = env if env is not None else EntornoTriaje(semilla=semilla)
    rng_agente = np.random.default_rng(semilla + 1)   # aleatoriedad de la exploración
    Q = np.zeros((N_ESTADOS, N_ACCIONES))

    # Decaimiento geométrico: epsilon_ep = epsilon_ini * k**ep, con k tal que el último
    # episodio llega exactamente a epsilon_fin.
    k = (epsilon_fin / epsilon_ini) ** (1.0 / max(episodios - 1, 1))

    recompensas = np.zeros(episodios)
    epsilons = np.zeros(episodios)
    snapshots = {}

    for ep in range(episodios):
        epsilon = epsilon_ini * k ** ep
        epsilons[ep] = epsilon
        s = env.reiniciar()
        total = 0.0
        hecho = False
        while not hecho:
            # epsilon-greedy: con probabilidad epsilon explora; si no, explota.
            if rng_agente.random() < epsilon:
                a = int(rng_agente.integers(N_ACCIONES))
            else:
                a = int(np.argmax(Q[s]))
            s_sig, r, hecho = env.paso(a)

            # Ecuación de Bellman (actualización de Q-Learning):
            #   Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]
            # El corchete es el "error de diferencia temporal": lo que pasó (r + valor
            # futuro estimado) menos lo que el agente esperaba (Q actual).
            # Se aprende del paso aunque sea el último del turno: el hospital sigue
            # operando, el turno es solo una ventana de medición (tarea continua).
            Q[s, a] += alpha * (r + gamma * np.max(Q[s_sig]) - Q[s, a])
            s = s_sig
            total += r
        recompensas[ep] = total
        if (ep + 1) in episodios_snapshot:
            snapshots[ep + 1] = Q.copy()

    return {"Q": Q, "recompensas": recompensas, "epsilons": epsilons,
            "snapshots": snapshots, "hiperparametros": {
                "alpha": alpha, "gamma": gamma, "epsilon_ini": epsilon_ini,
                "epsilon_fin": epsilon_fin, "episodios": episodios, "semilla": semilla}}


# --------------------------------------------------------------------------- #
# Políticas y evaluación
# --------------------------------------------------------------------------- #
def politica_optima(Q: np.ndarray) -> np.ndarray:
    """Política greedy: para cada estado, la acción con mayor Q."""
    return np.argmax(Q, axis=1)


def evaluar_politica(funcion_politica, env: EntornoTriaje, episodios: int = 1000) -> np.ndarray:
    """
    Recompensa total por turno de una política dada, SIN exploración ni aprendizaje.
    funcion_politica: callable (estado:int) -> acción:int.
    """
    totales = np.zeros(episodios)
    for ep in range(episodios):
        s = env.reiniciar()
        hecho = False
        while not hecho:
            s, r, hecho = env.paso(funcion_politica(s))
            totales[ep] += r
    return totales


def tabla_politica(Q: np.ndarray) -> list:
    """Lista de (nombre_estado, mejor_accion) para imprimir la política aprendida."""
    pol = politica_optima(Q)
    return [(nombre_estado(s), ACCIONES[pol[s]]) for s in range(N_ESTADOS)]


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # acentos en la consola de Windows
    except AttributeError:
        pass

    p = proporciones_niveles_fusion()
    print(f"Proporciones (fusión Sprint 2): bajo={p[0]:.3f} medio={p[1]:.3f} alto={p[2]:.3f}")
    res = entrenar_q_learning()
    Q = res["Q"]
    print("\nQ-table final (filas = estados, columnas = acciones):")
    print(f"{'estado':<36}" + "".join(f"{a:>20}" for a in ACCIONES))
    for s in range(N_ESTADOS):
        print(f"{nombre_estado(s):<36}" + "".join(f"{q:>20.2f}" for q in Q[s]))
    print("\nPolítica óptima:")
    for estado, accion in tabla_politica(Q):
        print(f"  {estado:<36} -> {accion}")
    RUTA_Q_TABLE.parent.mkdir(exist_ok=True)
    np.save(RUTA_Q_TABLE, Q)
    print(f"\nQ-table guardada en {RUTA_Q_TABLE}")


if __name__ == "__main__":
    main()
