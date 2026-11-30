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

## Pruebas

```bash
python -m pytest -q tests
```

## Limitaciones

Al ser sintético, el dataset refleja relaciones clínicas plausibles pero **no validadas
médicamente**. Los resultados del sistema no deben interpretarse como evidencia clínica.
