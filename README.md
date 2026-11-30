# Sistema Inteligente Híbrido de Triaje Clínico

Proyecto de la materia **Fundamentos de Inteligencia Artificial** — grupo **ITIID71**.

Sistema que combina un **motor de reglas del experto** (componente simbólico) con un
**modelo de aprendizaje supervisado** (componente estadístico) para decidir si un
paciente requiere atención prioritaria.

## Estructura

```
proyecto_triaje_hibrido/
├── data/                       # dataset clínico
├── reglas/reglas_experto.json  # base de conocimiento IF-THEN
├── src/
│   ├── generar_dataset.py      # genera el dataset sintético
│   ├── motor_reglas.py         # motor de inferencia por reglas
│   └── fusion_hibrida.py       # combinación reglas + modelo
├── notebooks/02_supervisado.ipynb
├── tests/test_motor_reglas.py
├── resultados/                 # gráficas y tablas exportadas
├── bitacora_ia.md              # registro del uso de IA (anexo evaluable)
├── requirements.txt
└── README.md
```

## Instalación

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

> En Windows, si `pip` falla al instalar `jupyterlab` por rutas largas, igual quedan instalados
> `nbconvert` e `ipykernel`, que es lo que necesita el notebook. Usa `python -m nbconvert`.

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

## Pruebas

```bash
python -m pytest -v
```

## Limitaciones

Al ser sintético, el dataset refleja relaciones clínicas plausibles pero **no validadas
médicamente**. Los resultados del sistema no deben interpretarse como evidencia clínica.
