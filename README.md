# Sistema Inteligente Híbrido de Triaje Clínico

Proyecto de la materia **Fundamentos de Inteligencia Artificial** — grupo **ITIID71**.

Sistema multimodal que combina **4 módulos** para decidir la prioridad de atención de un
paciente: un **motor de reglas del experto** (simbólico), un **modelo supervisado** fusionado
con las reglas, **K-Means + Q-Learning** (perfil del paciente y acción recomendada) y una
**CNN** que analiza la radiografía de tórax.

> **Prototipo académico de apoyo a la decisión. NO es un diagnóstico médico.**

> El informe técnico y la guía de defensa se entregan por Classroom.

**Demo final (Sprint 4):**

```bash
python demo_final.py                     # 3 pacientes nuevos -> resultados/reportes_demo.txt
python demo_final.py --fiebre 38.9 --edad 45 --presion_sistolica 130 --presion_diastolica 85 --bmi 26 --glucosa 110 --tos_seca si --imagen neumonia_clara.png --saturacion alta
```

## Estructura

```
proyecto_triaje_hibrido/
├── data/
│   ├── dataset_clinico.csv     # dataset clínico sintético
│   └── demo/                   # 3 radiografías para la demo (del ZIP de Colab)
├── reglas/reglas_experto.json  # base de conocimiento IF-THEN
├── src/
│   ├── generar_dataset.py      # genera el dataset sintético
│   ├── motor_reglas.py         # motor de inferencia por reglas
│   ├── fusion_hibrida.py       # combinación reglas + modelo
│   ├── q_learning_triaje.py    # MDP de triaje + agente Q-Learning
│   ├── cnn_radiografia.py      # CNN: predecir_imagen() (modelo local o precalculado)
│   └── sistema_integrado.py    # Sprint 4: integra los 4 módulos + reporte por paciente
├── notebooks/
│   ├── 02_supervisado.ipynb        # Módulo 2: KNN, SVM, MLP
│   ├── 03_no_supervisado.ipynb     # Módulo 3a: K-Means y SOM
│   ├── 04_refuerzo_qlearning.ipynb # Módulo 3b: MDP y Q-Learning
│   └── 05_cnn_radiografias.ipynb   # Módulo 4: CNN (se ejecuta en Google Colab)
├── tests/
│   ├── test_motor_reglas.py    # 71 pruebas del motor de reglas
│   ├── test_fusion.py          # 17 pruebas de la fusión híbrida
│   ├── test_q_learning.py      # 26 pruebas del entorno y del agente
│   ├── test_cnn.py             # 11 pruebas de la CNN (4 se saltan sin PyTorch)
│   └── test_integracion.py     # 26 pruebas del sistema integrado y la demo (sin PyTorch)
├── resultados/                 # gráficas, tablas y modelos exportados
│   ├── mejor_modelo.joblib     #   SVM + umbral (Módulo 2)
│   ├── kmeans.joblib           #   K-Means + scaler + nombres de clústeres (Módulo 3a)
│   ├── q_table.npy             #   Q-table del agente (Módulo 3b)
│   ├── cnn_mejor.pt            #   pesos de la CNN entrenada en Colab (Módulo 4)
│   ├── cnn_predicciones_demo.json  # predicciones de Colab para data/demo/
│   └── reportes_demo.txt       #   reportes de los 3 pacientes de demo_final.py
├── demo_final.py               # demo final: 3 pacientes o un paciente en vivo
├── bitacora_ia.md              # registro del uso de IA (anexo evaluable)
├── requirements.txt            # dependencias base (sin PyTorch)
├── requirements-cnn.txt        # extra del Módulo 4: torch, torchvision, medmnist
└── README.md
```

## Instalación

Requiere **Python 3.11**.

```bash
git clone https://github.com/kurapika321/proyecto_triaje_hibrido.git
cd proyecto_triaje_hibrido
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

**Dependencias separadas:**
- `requirements.txt` tiene la base de todos los módulos y **no incluye PyTorch**.
- `requirements-cnn.txt` tiene `torch`, `torchvision` y `medmnist`. Solo hace falta para ejecutar
  la CNN en local. **El Módulo 4 se ejecutó en Google Colab con GPU** (ver "Módulo 4 – CNN").

```bash
pip install -r requirements.txt -r requirements-cnn.txt   # opcional, ~130 MB extra
```

> En Windows, si `pip` falla al instalar `jupyterlab` por rutas largas, igual quedan instalados
> `nbconvert` e `ipykernel`, que es lo que necesita el notebook. Usa `python -m nbconvert`.

## Cómo correr todo (en este orden)

| Paso | Comando | Qué hace | Tiempo* |
|---|---|---|---|
| 1 | `python src/generar_dataset.py` | Regenera `data/dataset_clinico.csv` (idéntico byte por byte) | 1.1 s |
| 2 | `python src/motor_reglas.py` | Módulo 1: aplica las 12 reglas al dataset | 1.1 s |
| 3 | `python -m nbconvert --to notebook --execute --inplace notebooks/02_supervisado.ipynb` | Módulo 2 y fusión: entrena, evalúa y guarda `mejor_modelo.joblib` | 55.8 s |
| 4 | `python -m nbconvert --to notebook --execute --inplace notebooks/03_no_supervisado.ipynb` | Módulo 3a: K-Means y SOM; guarda `kmeans.joblib` | 17.6 s |
| 5 | `python -m nbconvert --to notebook --execute --inplace notebooks/04_refuerzo_qlearning.ipynb` | Módulo 3b: entrena el agente; guarda `q_table.npy` | 26.6 s |
| 6 | `python demo_final.py` | Sistema integrado: 3 pacientes nuevos con radiografía; guarda `resultados/reportes_demo.txt` | 3.2 s |
| 7 | `python -m pytest -v` | Todas las pruebas: **147 pasan, 4 se saltan** (requieren PyTorch) | 12.2 s |
| | | **Total** | **117.7 s** |

\* Medido en la corrida completa desde cero del Sprint 4 (Windows, Python 3.11, CPU).

- **Notebook 05 (CNN):** se ejecuta **en Google Colab** con GPU, no en local (aquí no hay
  PyTorch). Sus resultados ya están en `resultados/` y `data/demo/`, y el sistema integrado usa
  las predicciones precalculadas. Ver "Módulo 4 – CNN".
- Los `.joblib`, `q_table.npy` y los resultados de Colab ya vienen en el repositorio, así que
  los pasos 6 y 7 funcionan sin volver a entrenar.
- Demos individuales de cada módulo: `python src/fusion_hibrida.py`,
  `python src/q_learning_triaje.py` y `python src/cnn_radiografia.py`.
- Para comprobar que las dependencias se resuelven en un entorno limpio sin instalar nada:
  `pip install --dry-run --ignore-installed -r requirements.txt`.

## Dataset

**El dataset `data/dataset_clinico.csv` es SINTÉTICO.** Se genera con:

```bash
python src/generar_dataset.py
```

### ¿Por qué sintético?

1. **Privacidad:** no contamos con datos clínicos reales anonimizados ni con autorización
   para usarlos; un dataset sintético evita cualquier riesgo con datos de pacientes.
2. **Variables exactas:** el proyecto exige exactamente estas 7 variables, que no
   coinciden en un único dataset público.
3. **Reproducibilidad:** con semilla fija (`42`) cualquier integrante obtiene el mismo
   archivo, byte por byte.

### Variables

| Variable | Tipo | Rango | Unidad |
|---|---|---|---|
| `fiebre` | float | 35.5 – 41.0 | °C |
| `edad` | int | 1 – 95 | años |
| `presion_sistolica` | int | 85 – 200 | mmHg |
| `presion_diastolica` | int | 50 – 120 (siempre < sistólica) | mmHg |
| `bmi` | float | 15 – 45 | kg/m² |
| `glucosa` | int | 60 – 350 | mg/dL |
| `tos_seca` | bool | True / False | — |
| **`riesgo`** (objetivo) | int | 0 / 1 | 1 = atención prioritaria |

### Cómo se construye la etiqueta (y cómo se evita la fuga de información)

La columna `riesgo` **no** se obtiene de reglas IF-THEN. Se calcula una puntuación clínica
continua (logit) con términos suaves (softplus, exponenciales, sigmoides), una interacción
tos × fiebre y un **ruido latente gaussiano** que representa factores no observados. Esa
puntuación se transforma en probabilidad con la sigmoide y la etiqueta se **sortea** con una
distribución de Bernoulli. El intercepto se calibra para que la clase positiva quede en ~35 %.

Consecuencia: ninguna regla simple reproduce la etiqueta. Verificación (exactitud de reglas
de umbral contra `riesgo`): `fiebre>=38.5` → 0.680, `presion_sistolica>=160` → 0.671,
`glucosa>=200` → 0.654, regla OR combinada → 0.700. Si el motor de reglas acertara al 100 %,
el modelo supervisado no aportaría nada y la evaluación sería engañosa.

### Resumen

- 1000 filas × 8 columnas, sin nulos ni duplicados.
- Balance: `riesgo=0` → 644 (64.4 %), `riesgo=1` → 356 (35.6 %).

## Módulo 1 — Motor de Conocimiento Experto (Sprint 1)

Componente simbólico. La base de conocimiento está en `reglas/reglas_experto.json`
(12 reglas IF-THEN; las condiciones de cada regla se combinan con AND) y el motor de
inferencia en `src/motor_reglas.py`.

```bash
python src/motor_reglas.py
```

Imprime cuántas veces se disparó cada regla, el % de pacientes con al menos una regla y la
tabla cruzada de la alarma del experto (`confianza_max > 0`) contra `riesgo`. Guarda
`resultados/salida_reglas.csv` con tres columnas extra:

| Columna | Significado |
|---|---|
| `reglas_disparadas` | ids separados por coma, ordenados de mayor a menor confianza |
| `diagnostico_principal` | conclusión de la regla con mayor confianza (`sin_regla` si ninguna) |
| `confianza_max` | mayor confianza entre reglas de **riesgo** (`paciente_estable` no cuenta); 0.0 si ninguna |

| Id | Condición | Conclusión | Confianza |
|---|---|---|---|
| R01 | fiebre > 38.5 Y tos_seca == true | sospecha_infeccion_respiratoria | 0.92 |
| R02 | glucosa > 180 Y edad >= 60 | riesgo_metabolico_alto | 0.88 |
| R03 | presion_sistolica >= 180 | crisis_hipertensiva | 0.95 |
| R04 | presion_diastolica >= 120 | crisis_hipertensiva | 0.95 |
| R05 | 140 <= presion_sistolica < 180 | hipertension_etapa_2 | 0.75 |
| R06 | 90 <= presion_diastolica < 120 | hipertension_etapa_2 | 0.70 |
| R07 | presion_sistolica < 90 | hipotension | 0.85 |
| R08 | bmi >= 30 Y glucosa >= 126 | obesidad_con_glucosa_alterada | 0.80 |
| R09 | glucosa < 70 | hipoglucemia | 0.90 |
| R10 | fiebre >= 38.0 Y edad < 5 | fiebre_pediatrica | 0.87 |
| R11 | fiebre >= 38.0 Y edad >= 65 | fiebre_adulto_mayor | 0.86 |
| R12 | fiebre < 37.5 Y 90 <= sistólica < 140 Y diastólica < 90 Y 70 <= glucosa < 126 | paciente_estable | 0.70 |

Decisiones de diseño:
- Operadores resueltos con un diccionario del módulo `operator` (nunca `eval()`).
- El JSON se valida completo al cargarlo; cualquier error lanza `ErrorBaseConocimiento`.
- `tos_seca` se acepta como bool, 0/1 o texto (`"True"`/`"False"`).
- Si falta una variable, la regla no se dispara y se emite una advertencia (sin `KeyError`).

## Módulo 2 — Aprendizaje Supervisado (Sprint 2)

Componente estadístico, en `notebooks/02_supervisado.ipynb`. Compara **KNN**, **SVM** y **MLP**:
cada uno va en un `Pipeline` (`StandardScaler` + modelo) con `GridSearchCV` (StratifiedKFold de 5
y `scoring="recall"`), usando una división 80/20 estratificada.

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/02_supervisado.ipynb
```

(Equivale a `jupyter nbconvert ...`. Usamos `python -m` porque en el Python de Microsoft Store el
comando `jupyter` no queda en el PATH.)

Resultados en el conjunto de prueba (200 pacientes, 71 en riesgo), ordenados por Recall:

| Modelo | Mejores hiperparámetros | Accuracy | Precision | Recall | F1 | AUC | VP | VN | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| **SVM** | C=0.1, kernel=rbf, gamma=scale | 0.710 | 0.567 | **0.775** | 0.655 | 0.787 | 55 | 87 | 42 | 16 |
| MLP | (16,), alpha=0.01, lr=0.01 | 0.740 | 0.646 | 0.592 | 0.618 | 0.778 | 42 | 106 | 23 | 29 |
| KNN | k=3, euclidean, uniform | 0.685 | 0.559 | 0.535 | 0.547 | 0.688 | 38 | 99 | 30 | 33 |

**Mejor modelo: SVM.** Elegimos su umbral de decisión con probabilidades de validación cruzada
sobre el conjunto de entrenamiento, para no usar el de prueba en la elección. Se buscó Recall ≥ 0.90
con la mayor Precision posible y salió **umbral = 0.16**. En prueba da **Recall 0.930** y
**Precision 0.475** (5 FN y 73 FP). La justificación clínica de priorizar el Recall está en la
sección 7 del notebook.

Archivos generados en `resultados/`:

| Archivo | Contenido |
|---|---|
| `histogramas_variables.png` | distribución de las 7 variables por clase |
| `matrices_confusion.png` | matrices de confusión de los 3 modelos |
| `curvas_roc.png` | curvas ROC de los 3 modelos |
| `tabla_metricas.csv` | tabla comparativa |
| `umbral_precision_recall.png` | Precision y Recall contra el umbral |
| `mejor_modelo.joblib` | `dict` con `modelo` (Pipeline), `umbral`, `variables`, `hiperparametros` |

Para cargar el modelo:

```python
import joblib
paquete = joblib.load("resultados/mejor_modelo.joblib")
prob = paquete["modelo"].predict_proba(X[paquete["variables"]])[:, 1]   # tos_seca como 0/1
riesgo = (prob >= paquete["umbral"]).astype(int)
```

## Fusión híbrida — reglas + modelo (cierre del Sprint 2)

`src/fusion_hibrida.py` reutiliza el Módulo 1 (`motor_reglas.py`) y el modelo del Módulo 2
(`resultados/mejor_modelo.joblib`), sin duplicar código.

```bash
python src/fusion_hibrida.py
```

### Fórmula

$$puntuacion\_fusion = w \cdot prob\_ml + (1 - w) \cdot confianza\_reglas \qquad (w = 0.6)$$

- `prob_ml`: probabilidad de riesgo del SVM.
- `confianza_reglas`: mayor confianza entre las reglas de **riesgo** disparadas.
  `paciente_estable` no suma riesgo, y vale 0 si no se dispara ninguna regla de riesgo.

| Nivel | Condición |
|---|---|
| **ROJA** – urgencia inmediata | puntuación ≥ 0.75 **o** regla crítica (confianza ≥ 0.90) |
| **AMARILLA** – observación | puntuación ≥ umbral del modelo (0.16) |
| **VERDE** – alta a casa | el resto |

**Override de seguridad:** si se dispara una regla crítica (R01, R03, R04 o R09), el nivel nunca
baja de ROJA aunque el modelo dé una probabilidad baja. El conocimiento experto es la red de
seguridad contra los Falsos Negativos del modelo.

### Funciones principales

| Función | Uso |
|---|---|
| `evaluar_paciente_hibrido(paciente, w=0.6)` | dict con `prob_ml`, `reglas_disparadas`, `confianza_reglas`, `puntuacion_fusion`, `nivel_alerta` |
| `fusionar(prob_ml, diagnosticos, umbral, w)` | núcleo de la fórmula y del override (función pura) |
| `evaluar_lote_hibrido(df, w=0.6)` | evalúa un DataFrame completo |
| `generar_reporte(paciente, resultado)` | reporte de texto para la demo |

### Resultados en el conjunto de prueba (sección 9 del notebook)

| Sistema | Recall | Precision | F1 | VP | VN | FP | FN |
|---|---|---|---|---|---|---|---|
| Solo reglas | 0.789 | 0.519 | 0.626 | 56 | 77 | 52 | 15 |
| Solo ML (SVM, umbral 0.16) | **0.930** | 0.475 | 0.629 | 66 | 56 | 73 | **5** |
| **Híbrido (w = 0.6)** | 0.915 | 0.504 | **0.650** | 65 | 65 | 64 | 6 |

- **Frente a las reglas solas:** el híbrido baja los FN de 15 a 6.
- **Frente al modelo solo:** baja los FP de 73 a 64 a cambio de 1 FN más, y logra el mejor F1.
- **Elección de w = 0.6:** es el mejor F1 en validación cruzada entre w ∈ {0.4, …, 0.8}. Se
  eligió con los datos de entrenamiento, no con los de prueba.

Archivos: `resultados/comparacion_fusion.png`, `comparacion_fusion.csv` y `barrido_w_fusion.csv`.

## Módulo 3a — Aprendizaje No Supervisado: K-Means y SOM (Sprint 3)

Notebook `notebooks/03_no_supervisado.ipynb`. La columna `riesgo` se separa al inicio y **nunca** se usa
para entrenar: solo se consulta al final para interpretar los grupos. Los datos se estandarizan
(`StandardScaler`) porque K-Means y el SOM miden distancias.

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/03_no_supervisado.ipynb
```

**K-Means.** El método del codo es **ambiguo** (la inercia baja de forma suave, sin quiebre claro), así que
se decide con el coeficiente de silueta: el máximo está en **k = 4** (silueta = 0.244; k = 3 da 0.236 y
k = 5 da 0.213). Una silueta de ≈ 0.24 es baja: los grupos son tendencias que se traslapan, no islas.

| Perfil (nombre automático) | Pacientes | Rasgos | % de riesgo |
|---|---|---|---|
| Jóvenes sanos (signos normales) | 366 | edad ≈ 28, presión ≈ 112/71, glucosa ≈ 101 | 13.9 % |
| Adultos mayores hipertensos | 377 | edad ≈ 66, presión ≈ 145/91 | 43.8 % |
| Febriles con tos seca | 200 | fiebre ≈ 37.9 °C, ≈ 98 % con tos | 53.0 % |
| Hiperglucémicos | 57 | glucosa ≈ 244 mg/dL | 59.6 % |

Validación externa (solo interpretativa): el Adjusted Rand Index contra `riesgo` es **0.088**. Es bajo y
esperable: se comparan 4 perfiles contra 2 clases con ruido. Aun así el % de riesgo varía de 14 % a 60 %
entre clústeres (global: 35.6 %), es decir, los grupos ordenan el riesgo sin haberlo visto.

**SOM (MiniSom).** Malla 10 × 10 (100 neuronas; la heurística 5·√n da ≈ 158, se eligió una malla algo
menor para que el mapa sea legible con ≈ 10 pacientes por neurona), `sigma = 1.5`,
`learning_rate = 0.5`, `random_seed = 42`, 5000 iteraciones con `train_random`. El notebook imprime los
errores de cuantización y topográfico y compara el SOM con K-Means (ARI y pureza). Las cifras exactas del
SOM salen al ejecutar el notebook.

Archivos generados en `resultados/`:

| Archivo | Contenido |
|---|---|
| `kmeans_codo_silueta.png` | método del codo y coeficiente de silueta (k = 1..10) |
| `perfiles_clusters.csv` | medias en unidades originales, tamaño y nombre clínico por clúster |
| `kmeans_pca.png` | clústeres proyectados con PCA (PC1 34.5 % + PC2 18.6 % = 53.2 % de la varianza) |
| `som_umatrix.png` | U-Matrix: las zonas claras son fronteras entre grupos |
| `som_riesgo.png` | neuronas activadas (tamaño) coloreadas por % de riesgo (interpretación post-hoc) |
| `som_componentes.png` | mapas de componentes: una variable por subgráfica |
| `kmeans.joblib` | `dict` con `modelo` (KMeans), `scaler`, `variables`, `k` y `nombres_clusters` |

## Módulo 3b — Aprendizaje por Refuerzo: MDP y Q-Learning (Sprint 3)

Entorno propio con `numpy` (sin `gym`) en `src/q_learning_triaje.py` y análisis en
`notebooks/04_refuerzo_qlearning.ipynb`.

```bash
python src/q_learning_triaje.py     # entrena y muestra la política
python -m nbconvert --to notebook --execute --inplace notebooks/04_refuerzo_qlearning.ipynb
```

**MDP (S, A, R, P, γ).**
- **Estados (6):** nivel de riesgo {bajo, medio, alto} × saturación {baja, alta}. Relación con la fusión del
  Sprint 2: VERDE → bajo, AMARILLA → medio, ROJA → alto.
- **Acciones (3):** `alta_casa`, `observacion`, `urgencia_inmediata`.
- **Transiciones:** cada paso llega un paciente nuevo; su riesgo se sortea con las proporciones de la
  **fusión del Sprint 2** sobre el dataset (bajo 0.333, medio 0.525, alto 0.142). La saturación cambia de
  forma estocástica según la acción (urgencia la sube, el alta la baja). Episodio = turno de 50 pacientes.
- **γ = 0.9.**

**Tabla de recompensas** (saturación baja; con saturación alta, urgencia a un paciente que *no* es de riesgo
alto resta 5 más):

| Riesgo | `alta_casa` | `observacion` | `urgencia_inmediata` |
|---|---|---|---|
| Bajo | **+10** | −2 | −5 |
| Medio | −20 | **+10** | −2 |
| Alto | **−50** | −10 | **+10** |

Los valores +10 (atención oportuna) y −50 (alta a un crítico) son los del documento del docente; el resto
son penalizaciones intermedias razonables.

**Q-Learning tabular:** `Q[6, 3]` en ceros, α = 0.1, γ = 0.9, ε-greedy con decaimiento de 1.0 a 0.01,
5000 episodios, semilla 42. Actualización de Bellman:
`Q(s,a) ← Q(s,a) + α [r + γ · max Q(s',a') − Q(s,a)]`.

**Resultados:**

| Evidencia | Valor |
|---|---|
| Recompensa media por turno, primeros 100 episodios → últimos 100 | −209.5 → 494.3 (techo teórico: 500) |
| Desviación estándar relativa de la media móvil (últimos 500 episodios) | 0.41 % |
| Diferencia máxima de la Q-table entre el episodio 4500 y el 5000 | 0.000 |
| Política en riesgo alto (ambas saturaciones) | `urgencia_inmediata` (nunca `alta_casa`, verificado con `assert`) |

El rango (máx − mín) de la media móvil en los últimos 500 episodios sale en 1.39 %: se debe a la
exploración residual (ε entre 0.016 y 0.010), no a que el agente siga aprendiendo; el notebook lo explica.

Política óptima aprendida: riesgo bajo → `alta_casa`, medio → `observacion`, alto → `urgencia_inmediata`
(en saturación baja y alta).

Comparación en 1000 turnos de evaluación sin exploración:

| Política | Recompensa media por turno |
|---|---|
| **Q-Learning (aprendida)** | **500.0** |
| Aleatoria | −236.0 |
| Siempre `urgencia_inmediata` | −230.6 |

**Sensibilidad (−50 → −10).** La política **no cambia**, pero el margen de `urgencia_inmediata` sobre
`alta_casa` en riesgo alto baja de 60 a 20 puntos. Se mantiene −50 porque los errores son asimétricos:
mandar de más a urgencia cuesta recursos; dar el alta a un crítico puede costar una vida (mismo argumento
que el Recall del Módulo 2).

**Limitación (para la defensa).** El MDP pedido es sencillo: el riesgo del siguiente paciente no depende de
la acción y la saturación solo penaliza acciones que ya no eran las óptimas. Por eso la Q-table sale
«redonda» (Q(s,a) = r(s,a) + 90, porque el valor óptimo de cualquier estado es 10 / (1 − 0.9) = 100) y la
política coincide con la mejor acción inmediata. Un MDP con colas, camas limitadas o pacientes que
empeoran sí haría que γ y la saturación cambiaran la política.

Archivos generados en `resultados/`: `q_table.npy`, `qlearning_convergencia.png`, `qtable_heatmap.png`.

## Módulo 4 – CNN para radiografías de tórax (Sprint 4)

Red neuronal convolucional propia que clasifica radiografías de tórax **reales** en **NORMAL** o
**NEUMONÍA**.

**Dataset:** PneumoniaMNIST de **MedMNIST v2** (Yang et al., 2023, *Scientific Data* 10:41).
- Son radiografías pediátricas (niños de 1 a 5 años) del conjunto de Kermany et al. (2018).
- Usamos la resolución de 64 × 64 y los splits oficiales de train, val y test.
- Licencia CC BY 4.0.

**Arquitectura:** 3 bloques `Conv2d 3×3 → BatchNorm → ReLU → MaxPool2d` con 32, 64 y 128 filtros,
y después `Flatten → Dropout 0.3 → Densa 128 → ReLU → Dropout 0.3 → Densa 2`.

**Entrenamiento:**
- Adam con lr = 0.001 y CrossEntropyLoss con **pesos de clase**, por el desbalance de
  ≈ 3 neumonías por cada normal.
- Lotes de 64, hasta 20 épocas, con early stopping sobre `val_loss` (paciencia 4).
- Data augmentation (rotación ±10° y volteo horizontal leve) **solo en entrenamiento**.

### Resultados (ejecución en Colab, GPU Tesla T4)

| Dato | Valor |
|---|---|
| Parámetros entrenables | **1,142,082** (93,120 convolucionales + 1,048,962 densos) |
| Épocas | **15** de 20 (early stopping; mejor época 11, `val_loss` = 0.0618) |
| Tiempo de entrenamiento | **0.6 min** |
| Versiones | torch 2.14.1+cu130, torchvision 0.29.1+cu130, medmnist 3.0.2 |

En el conjunto de prueba (624 radiografías: 390 con neumonía y 234 normales):

| Accuracy | Precision | **Recall NEUMONÍA** | F1 | AUC | VP | VN | FP | FN |
|---|---|---|---|---|---|---|---|---|
| 0.867 | 0.832 | **0.987** | 0.903 | 0.950 | 385 | 156 | 78 | 5 |

- **Neumonías:** solo **5 de 390** quedan sin detectar (1.3 %). El costo son 78 falsas alarmas
  sobre 234 normales (33 %).
- **Sobreajuste:** es leve. Después de la época 11, `val_loss` subió mientras la pérdida de
  entrenamiento seguía bajando, y el early stopping conservó los pesos de esa época.
- **Validación vs. prueba:** la exactitud en validación (≈ 0.97) es mayor que en prueba (0.867).
  Validación sale del mismo conjunto que entrenamiento, mientras que prueba viene de la partición
  original de Kermany, con otra proporción de clases (37.5 % normales contra 25.8 % en
  entrenamiento). La cifra que se reporta es la de prueba.
- **Errores:** los falsos positivos más seguros son placas muy claras (subexpuestas), que la red
  confunde con opacidad. Uno de los falsos negativos tiene electrodos de monitoreo sobre el
  tórax. El análisis completo está en la sección 7 del notebook.

**Demo** (`data/demo/`):

| Imagen | Real | Predicción | P(neumonía) |
|---|---|---|---|
| `normal_clara.png` | NORMAL | NORMAL | 0.000 |
| `neumonia_clara.png` | NEUMONÍA | NEUMONÍA | 1.000 |
| `dudosa.png` | NORMAL | NORMAL | 0.491 |

Figuras: `resultados/cnn_ejemplos.png`, `cnn_curvas.png`, `cnn_matriz_confusion.png` y
`cnn_errores.png`.

### El Módulo 4 se ejecutó en Google Colab con GPU

**Limitación de infraestructura:** la conexión del equipo local no permitió instalar PyTorch
(≈ 127 MB; las descargas se cortaban con errores SSL).

- **Dónde se entrenó:** en Google Colab, que ya trae PyTorch y ofrece GPU. El notebook
  `notebooks/05_cnn_radiografias.ipynb` es **autocontenido**: se sube a Colab sin clonar el repo.
- **Qué genera:** al final descarga `salida_cnn.zip`.
- **Por qué hay dos copias de la arquitectura:** el notebook trae su propia copia de la
  arquitectura y del preprocesamiento, **idéntica** a la de `src/cnn_radiografia.py`. Si
  difirieran, `cnn_mejor.pt` no cargaría, y `tests/test_cnn.py` lo detecta en cuanto PyTorch
  está instalado.

**Cómo ejecutarlo:**
1. Abre https://colab.research.google.com, ve a **Archivo → Subir cuaderno** y elige
   `notebooks/05_cnn_radiografias.ipynb`.
2. Ve a **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU (T4)**.
3. Ve a **Entorno de ejecución → Ejecutar todas**. Al final se descarga `salida_cnn.zip`.
4. Copia los archivos al repositorio así:

| Archivo del ZIP (`salida_cnn/…`) | Carpeta del repositorio |
|---|---|
| `cnn_mejor.pt` | `resultados/` |
| `cnn_ejemplos.png`, `cnn_curvas.png`, `cnn_matriz_confusion.png`, `cnn_errores.png` | `resultados/` |
| `cnn_metricas.json`, `cnn_predicciones_demo.json` | `resultados/` |
| `normal_clara.png`, `neumonia_clara.png`, `dudosa.png` | `data/demo/` |
| El notebook ya ejecutado (en Colab: Archivo → Descargar → Descargar .ipynb) | `notebooks/05_cnn_radiografias.ipynb` (reemplaza al actual) |

### `predecir_imagen` y sus dos modos

```python
import sys; sys.path.insert(0, "src")
from cnn_radiografia import predecir_imagen
predecir_imagen("data/demo/neumonia_clara.png")
# {"clase": "NEUMONÍA", "prob_neumonia": ..., "origen": "..."}
```

| Situación | Qué hace | `origen` |
|---|---|---|
| PyTorch instalado y `resultados/cnn_mejor.pt` presente | Carga el modelo y predice. Acepta ruta, arreglo NumPy o imagen PIL | `modelo PyTorch local` |
| Sin PyTorch (o sin el modelo) | Busca la imagen **por nombre** en `resultados/cnn_predicciones_demo.json`, con las probabilidades que dio el mismo modelo en Colab | `predicción precalculada en Colab` |
| Sin PyTorch e imagen que no está en el JSON | Lanza `RuntimeError` con un mensaje claro: **nunca inventa una predicción** | — |

Así la demo y la integración final funcionan en cualquier computadora. En cuanto alguien instale
`requirements-cnn.txt`, se usa el modelo real; `test_modelo_local_reproduce_las_predicciones_de_colab`
comprueba que ambos modos coinciden.

```bash
python src/cnn_radiografia.py      # clasifica las 3 imágenes de data/demo/
```

## Sistema integrado multimodal (Sprint 4)

`src/sistema_integrado.py` reúne los 4 módulos:
- `evaluar_paciente_completo(datos_tabulares, imagen, saturacion="baja")` devuelve un diccionario.
- `generar_reporte(resultado)` produce el reporte de texto de cada paciente.

### Arquitectura y flujo de datos

```
               datos tabulares (7 variables)                         radiografía (PNG)
                            │                                               │
       ┌────────────────────┼───────────────────────┐                       │
       ▼                    ▼                       ▼                       ▼
┌────────────────┐  ┌──────────────────┐  ┌───────────────────┐  ┌───────────────────┐
│ M1 Reglas JSON │  │ M2 SVM           │  │ M3a K-Means       │  │ M4 CNN            │
│ motor_reglas   │  │ prob_ml          │  │ perfil clínico    │  │ prob_neumonia     │
└───────┬────────┘  └────────┬─────────┘  └─────────┬─────────┘  │ (local o Colab)   │
        │ reglas + confianza │                      │            └─────────┬─────────┘
        └─────────┬──────────┘                      │                      │
                  ▼                                 │                      │
  ┌───────────────────────────────┐                 │                      │
  │ FUSIÓN 0.6·prob_ml + 0.4·conf │                 │                      │
  │ + override por regla crítica  │                 │                      │
  │ -> VERDE / AMARILLA / ROJA    │                 │                      │
  └──────┬─────────────────┬──────┘                 │                      │
         ▼                 ▼                        │                      │
┌──────────────────┐  ┌────────────────────────────────────────────────────────┐
│ M3b Q-Learning   │  │ INTEGRACIÓN CNN vs. R01                                │
│ (riesgo,         │  │ convergente -> ROJA · discrepancia -> revisión médica  │
│ saturación)      │  │ la imagen nunca baja el nivel                          │
│ -> acción        │  └───────────────────────────┬────────────────────────────┘
└────────┬─────────┘                              │
         └──────────────────┬─────────────────────┘
                            ▼
     REPORTE: signos, reglas, prob_ml, nivel, clúster, acción, imagen,
              nivel final, recomendación y aviso de prototipo académico
```

### Lógica de integración con la imagen

Se compara la CNN (neumonía si `prob_neumonia ≥ 0.5`) con la regla **R01** (fiebre > 38.5 y tos
seca), porque las dos evalúan lo mismo: si hay infección pulmonar.

| CNN | R01 | Resultado |
|---|---|---|
| neumonía | se dispara | **Evidencia convergente:** se refuerza la alerta a **ROJA** |
| neumonía | no | **Discrepancia: requiere revisión médica**; si el nivel era VERDE, sube a AMARILLA |
| normal | se dispara | **Discrepancia: requiere revisión médica**; el nivel **no baja** |
| normal | no | Concordante: el nivel no cambia |
| 0.4 ≤ P < 0.6 | cualquiera | **Indeterminada:** se informa, pero no modifica el nivel |

**Reglas de seguridad y por qué:**
- **La imagen nunca baja el nivel**, y nunca lleva a VERDE por sí sola. Una placa normal a
  64 × 64 no descarta una infección temprana que ya muestran los signos clínicos.
- **La imagen sí puede subirlo.** Mandar a casa a alguien con una placa sugestiva de neumonía
  sería un Falso Negativo, el error más grave en triaje.
- **El agente RL** recibe el riesgo del nivel de la fusión (VERDE → bajo, AMARILLA → medio,
  ROJA → alto). Si la imagen cambia el nivel, el reporte también muestra la acción para el nivel
  final, y la recomendación usa esa última.

### Imágenes y PyTorch

- En local **no hay PyTorch**: la CNN usa las predicciones precalculadas en Colab para las 3
  imágenes de `data/demo/` (`normal_clara.png`, `neumonia_clara.png`, `dudosa.png`).
- Si la ruta **no existe**, `evaluar_paciente_completo` lanza `ErrorImagen` con un mensaje claro.
- Si la imagen existe pero no tiene predicción (o si `imagen=None`), evalúa los Módulos 1 a 3 y
  lo avisa en el reporte. **Nunca inventa una probabilidad.**
- `demo_final.py --imagen` acepta solo imágenes de `data/demo/` (basta con el nombre). Si el
  docente pide otra, la demo **avisa** y evalúa sin imagen, en lugar de fallar.

### Pacientes de la demo (nuevos)

| Paciente | Signos | Imagen | Reglas | prob_ml | Nivel final | Agente | Integración |
|---|---|---|---|---|---|---|---|
| A · sano | 36.5 °C, 34 años, 116/74, IMC 22.4, glucosa 88, sin tos | `normal_clara.png` (P = 0.000) | R12 | 0.051 | **VERDE** | alta_casa | concordante |
| B · límite | 38.2 °C, 55 años, 138/86, IMC 28.7, glucosa 150, tos | `dudosa.png` (P = 0.491) | ninguna | 0.674 | **AMARILLA** | observacion | imagen indeterminada |
| C · crítico | 39.8 °C, 68 años, 150/95, IMC 27.5, glucosa 135, tos | `neumonia_clara.png` (P = 1.000) | R01, R11, R05, R06 | 0.770 | **ROJA** | urgencia_inmediata | evidencia convergente |

Los reportes completos están en `resultados/reportes_demo.txt`.

## Pruebas

```bash
python -m pytest -v
```

Las pruebas incluyen: 71 del motor de reglas (casos límite de cada regla, JSON inválido, datos
faltantes, formatos de `tos_seca`), 17 de la fusión (crítico → ROJA, sano → VERDE, override con
`prob_ml` baja, límites de los niveles) y 26 de Q-Learning (recompensa de cada par riesgo–acción,
episodio de 50 pacientes, reproducibilidad, Q-table sin NaN y política que nunca da de alta a un
paciente de riesgo alto).

Además hay **11 pruebas de la CNN**:
- 6 del modo precalculado corren sin PyTorch: búsqueda por nombre, error claro con imágenes
  desconocidas o arreglos, y JSON faltante.
- 1 valida el JSON real de Colab y las imágenes de `data/demo/`.
- 4 requieren PyTorch: comprueban que la arquitectura coincide con la de Colab y que el modelo
  local reproduce sus predicciones.

Además hay **26 pruebas de integración** (`tests/test_integracion.py`), que **no dependen de
PyTorch**:
- Crítico → ROJA con evidencia convergente; sano → VERDE; los 3 pacientes de la demo dan
  VERDE, AMARILLA y ROJA.
- Imagen inexistente → `ErrorImagen` claro. Imagen sin predicción o sin imagen → se evalúa
  con M1–M3 sin fallar.
- Toda la tabla de integración, incluida la garantía de que la imagen nunca baja el nivel.
- La demo avisa si la imagen no es de `data/demo/`.

**Resultado actual: 147 pasan y 4 se saltan** (las que requieren PyTorch).

## Limitaciones

- **Dataset clínico:** al ser sintético, refleja relaciones clínicas plausibles pero **no
  validadas médicamente**. Los resultados del sistema no deben interpretarse como evidencia
  clínica.
- **Infraestructura del Módulo 4:** la CNN se entrenó en Google Colab porque PyTorch no se pudo
  instalar en el equipo local. Sin PyTorch, `predecir_imagen` solo clasifica las 3 imágenes de
  demo, con las predicciones precalculadas en Colab. Por eso la demo en vivo solo acepta esas
  3 radiografías.
- **Integración con reglas fijas:** la combinación CNN + reglas usa una tabla diseñada a mano
  (con R01 como referencia respiratoria), no aprendida de datos. No existe un dataset que una
  los signos vitales sintéticos con radiografías reales del mismo paciente.
- **Radiografías de 64 × 64:** las imágenes de MedMNIST son de baja resolución. Detalles finos
  (opacidades pequeñas) se pierden, así que la CNN es una herramienta académica, no diagnóstica.
