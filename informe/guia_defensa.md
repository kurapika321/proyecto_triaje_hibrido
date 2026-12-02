# Guía de defensa — Sistema Inteligente Híbrido de Triaje Clínico

Fundamentos de IA · ITIID71 · Docente: MGTI. Félix Alberto Díaz Moreno
Integrantes: Luis Francisco Durán Sánchez y [COMPAÑERO]

> Todas las cifras salen de los archivos del repositorio: `resultados/*.csv`,
> `resultados/cnn_metricas.json`, las salidas de los notebooks y `resultados/reportes_demo.txt`.
> Si el docente pregunta por un número, dile de qué archivo sale.

---

## 1. Preguntas probables por módulo

### Módulo 1 — Reglas y motor de inferencia

1. **¿Qué es un sistema basado en conocimiento?**
   Separa el *conocimiento* (12 reglas IF-THEN en `reglas/reglas_experto.json`) del *motor de
   inferencia* (`src/motor_reglas.py`), que las aplica a cada paciente. Para cambiar una regla
   no hay que tocar código.
2. **¿Por qué no usaron `eval()` para las condiciones?**
   Porque `eval` ejecuta cualquier texto como código: un JSON malicioso podría borrar archivos.
   Se usa un diccionario que traduce `">"` a `operator.gt`, así que solo se aceptan 5 operadores.
3. **¿De dónde salen los umbrales?**
   De guías clínicas: ACC/AHA para presión (crisis ≥ 180/120, etapa 2 ≥ 140/90) y ADA para
   glucosa (≥ 126 diabetes, < 70 hipoglucemia). La fiebre se define como ≥ 38 °C.
4. **¿Qué es la "confianza" de una regla?**
   Qué tan seguro está el experto de la conclusión (0 a 1). Las reglas con ≥ 0.90 son
   **críticas** (R01, R03, R04, R09) y activan el *override* a ROJA en la fusión.
5. **¿Qué pasa si falta una variable?**
   La regla que la necesita no se dispara y se emite una advertencia (`UserWarning`); el motor
   no truena con `KeyError`.
6. **¿Por qué no basta con las reglas?**
   Usadas como alarma dan 96 FN sobre 1000 pacientes (sensibilidad ≈ 73 %), y el 15.1 % de los
   pacientes "límite" no dispara ninguna regla. Esa zona gris la cubre el modelo supervisado.
7. **¿Por qué R12 (paciente estable) no suma riesgo?**
   Porque es una conclusión de *ausencia* de riesgo. Si su 0.70 entrara a la fusión, un paciente
   sano subiría a AMARILLA.

### Módulo 2 — Supervisado (KNN, SVM, MLP) y fusión

1. **¿Por qué `StandardScaler` va dentro del Pipeline?**
   Para que en cada pliegue de la validación cruzada el escalador se ajuste **solo** con los
   datos de entrenamiento de ese pliegue. Si se escalara todo antes, la media y la desviación
   incluirían datos de validación (fuga de información). Además, KNN, SVM y MLP usan distancias
   o gradientes, y sin escalar la glucosa (60–350) dominaría a la fiebre (35–41).
2. **¿Qué es un FN aquí y por qué importa?**
   Un paciente en riesgo al que el sistema manda a casa. Es el error más grave porque puede
   costar una vida; un FP solo cuesta una consulta extra. Por eso se optimizó el **Recall**.
3. **¿Por qué no usar Accuracy?**
   Decir "todos sanos" da Accuracy 0.645 con Recall 0: mandaría a casa a los 71 pacientes en
   riesgo de la prueba.
4. **¿Por qué el umbral es 0.16?**
   Se eligió con probabilidades de validación cruzada sobre el entrenamiento
   (`cross_val_predict`), nunca con la prueba. La regla fue: Recall ≥ 0.90 en CV y, entre esos
   umbrales, la mejor Precision. 0.16 dio Recall 0.909 y Precision 0.459 en CV. En prueba, los FN
   bajaron de 25 a 5 (Recall 0.930), a cambio de 73 FP.
5. **¿Por qué ganó la SVM?**
   Tuvo el mejor Recall en CV (0.758) y en prueba (0.775) y el mejor AUC (0.787). El kernel RBF
   capta relaciones no lineales, y la etiqueta se generó así. `class_weight="balanced"` compensa
   que solo el 35.6 % sea de riesgo.
6. **¿Por qué la fusión no bajó los FN frente al ML solo?**
   Porque sin reglas disparadas, la puntuación es 0.6 · prob_ml, y AMARILLA pide ≥ 0.16; es decir,
   prob_ml ≥ 0.27 en vez de 0.16. Por eso un paciente más quedó en VERDE (5 → 6 FN). A cambio, la
   fusión bajó los FP (73 → 64), subió la Precision (0.475 → 0.504) y dio el mejor F1 (0.650).
   Lo reportamos tal cual.
7. **¿Cómo eligieron w = 0.6?**
   Probamos w de 0.4 a 0.8 con validación cruzada del entrenamiento; 0.6 dio el mejor F1 en CV
   (0.604). No se eligió con la prueba.
8. **¿Qué es el override?**
   Si se dispara una regla crítica (confianza ≥ 0.90), el nivel es ROJA aunque el modelo dé una
   probabilidad baja. Es una red de seguridad: en prueba actuó en 26 pacientes.

### Módulo 3a — K-Means y SOM

1. **¿Por qué se quitó la columna `riesgo`?**
   Porque es aprendizaje **no supervisado**: el objetivo es descubrir grupos sin la etiqueta.
   Solo se usó después para *validar* los grupos.
2. **¿Cómo eligieron k = 4?**
   El codo fue ambiguo (la inercia baja suave), así que se decidió con la **silueta**, que fue
   máxima en k = 4 (0.244). Es una separación modesta, y así se documentó.
3. **¿Qué es la silueta?**
   Para cada punto compara su distancia media a su propio clúster con la del clúster vecino más
   cercano. Va de −1 a 1: cerca de 1, los grupos están bien separados.
4. **¿Qué es la U-Matrix?**
   Es un mapa del SOM donde cada celda muestra la distancia promedio entre los pesos de una
   neurona y los de sus vecinas. Las zonas claras (distancias grandes) son **fronteras** entre
   grupos y las oscuras son regiones de pacientes parecidos.
5. **¿Qué significan los errores del SOM?**
   El de **cuantización** (0.995) es la distancia media de cada paciente a su neurona ganadora
   (qué tan bien lo representa). El **topográfico** (0.178) es el % de pacientes cuya primera y
   segunda neurona más cercana no son vecinas (qué tan bien se conserva la forma de los datos).
6. **El ARI contra `riesgo` es 0.088, ¿los clústeres no sirven?**
   Sí sirven: comparan 4 perfiles con 2 clases que tienen ruido, así que el ARI sale bajo. Pero
   el riesgo cambia mucho entre grupos: 13.9 % en jóvenes sanos y 59.6 % en hiperglucémicos.
   K-Means y el SOM coinciden (ARI 0.78, pureza 90.7 %).
7. **¿Por qué escalar antes de K-Means?**
   K-Means usa distancia euclidiana. Sin escalar, la presión y la glucosa dominarían.

### Módulo 3b — MDP y Q-Learning

1. **Define el MDP.**
   - **S:** 6 estados, riesgo (bajo, medio, alto) × saturación (baja, alta).
   - **A:** 3 acciones, alta_casa, observacion y urgencia_inmediata.
   - **R:** la tabla de recompensas, con +10 si la acción es la adecuada y −50 por dar de alta a
     un paciente de riesgo alto.
   - **P:** las transiciones; los pacientes llegan con las proporciones de la fusión.
   - **γ = 0.9.**
2. **Explica la ecuación de Bellman (actualización de Q-Learning).**
   `Q(s,a) ← Q(s,a) + α · [ r + γ · maxₐ′ Q(s′,a′) − Q(s,a) ]`
   - El corchete es el **error de diferencia temporal**: lo que realmente obtuvo el agente
     (recompensa inmediata + valor futuro estimado) menos lo que esperaba.
   - **α = 0.1** decide cuánto se corrige el valor con cada experiencia.
   - **γ = 0.9** decide cuánto importa el futuro.
3. **¿Qué es exploración vs. explotación (ε-greedy)?**
   Con probabilidad ε el agente elige una acción al azar para explorar; si no, la mejor conocida.
   ε baja de 1.0 a 0.01: al inicio explora todo y al final explota lo aprendido.
4. **¿Cómo saben que convergió?**
   - La recompensa media pasó de −209.5 a 494.3.
   - La media móvil varió 0.41 % (desviación relativa).
   - La Q-table no cambió entre los episodios 4500 y 5000.
5. **¿Cuál es la política óptima?**
   - Riesgo bajo → alta_casa.
   - Riesgo medio → observacion.
   - Riesgo alto → urgencia_inmediata.
   - Gana 500 por turno, contra −236 de una política aleatoria.
6. **¿Por qué la saturación no cambia la política?**
   En este MDP sencillo el valor óptimo de todos los estados es 100, y la penalización por
   saturación (−5) no alcanza para cambiar la mejor acción. Es una limitación documentada.
7. **¿Por qué −50 y no −10?**
   Con −10 la política no cambia, pero el margen de seguridad en riesgo alto baja de 60 a 20
   puntos. Con −50 queda muy claro que dar de alta a un paciente crítico es el peor error.

### Módulo 4 — CNN de radiografías

1. **¿Qué hace una convolución?**
   Desliza un filtro pequeño (3×3) sobre la imagen y detecta patrones locales como bordes,
   texturas u opacidades. Los pesos del filtro se **aprenden**.
2. **¿Qué hace MaxPooling?**
   Toma el valor máximo de cada ventana de 2×2 y reduce la imagen a la mitad. Así baja el
   cómputo, da tolerancia a pequeños desplazamientos y permite que las capas siguientes "vean"
   una zona más grande.
3. **¿Para qué BatchNorm y Dropout?**
   **BatchNorm** normaliza las activaciones de cada lote, lo que estabiliza y acelera el
   entrenamiento. **Dropout 0.3** apaga al azar el 30 % de las neuronas al entrenar, para que la
   red no memorice (sobreajuste).
4. **¿Cómo manejaron el desbalance?**
   Con **pesos de clase** en la entropía cruzada, inversos a la frecuencia de cada clase (74 % de
   neumonía en entrenamiento). Así equivocarse con la clase minoritaria cuesta más.
5. **¿Hubo sobreajuste?**
   Leve: después de la época 11 la pérdida de entrenamiento siguió bajando y la de validación
   subió. El early stopping (paciencia 4) se quedó con los pesos de la época 11.
6. **¿Por qué la exactitud en validación (≈ 0.97) es mayor que en prueba (0.867)?**
   La prueba viene de otra partición, con más normales (37.5 % contra 25.8 %), y casi todos los
   errores son FP. La cifra honesta es la de prueba.
7. **Resultados en prueba.**
   - Recall de neumonía 0.987: detectó 385 de 390 (5 FN).
   - Precision 0.832, F1 0.903 y AUC 0.950.
   - 78 falsas alarmas sobre 234 normales.
8. **¿Por qué en Colab?**
   La conexión local no permitió descargar PyTorch (~127 MB). Se entrenó en Colab con una GPU T4
   (0.6 min). En local, `predecir_imagen` usa las predicciones que se guardaron en Colab.

### Integración y demo

1. **¿Cómo se combina la imagen con los demás módulos?**
   La CNN (neumonía si P ≥ 0.5) se compara con R01 (fiebre > 38.5 y tos seca):
   - Si coinciden, es **evidencia convergente** y el nivel pasa a ROJA.
   - Si se contradicen, es **discrepancia: requiere revisión médica**.
2. **¿Por qué la imagen nunca baja el nivel?**
   Una placa normal de 64×64 no descarta una infección temprana que ya muestran los signos
   clínicos. Bajar el nivel podría causar un FN.
3. **¿Y si la probabilidad es 0.49?**
   Entre 0.4 y 0.6 la imagen se reporta como **indeterminada**: se informa, pero no cambia el
   nivel (paciente B, `dudosa.png`).
4. **¿Qué pasa si les dan otra imagen?**
   En local solo hay predicciones para las 3 imágenes de `data/demo/`. El sistema **avisa** y
   evalúa con los Módulos 1 a 3; no inventa una probabilidad.

---

## 2. Las 10 líneas de código que más probablemente señalará el docente

| # | Dónde | Línea | Qué hace y por qué |
|---|---|---|---|
| 1 | `notebooks/02_supervisado.ipynb`, celda 7 | `train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEMILLA)` | Separa 80/20. `stratify=y` mantiene 35.6 % de riesgo en ambos lados, y la semilla lo hace reproducible. La prueba no se toca hasta el final. |
| 2 | `notebooks/02_supervisado.ipynb`, celda 13 | `Pipeline([("escalador", StandardScaler()), ("modelo", SVC(probability=True, class_weight="balanced"))])` | El escalador vive dentro del Pipeline, así que en cada pliegue se ajusta solo con entrenamiento (sin fuga). `probability=True` da las probabilidades para mover el umbral; `balanced` compensa el desbalance. |
| 3 | `notebooks/02_supervisado.ipynb`, celda 9 | `GridSearchCV(pipeline, rejilla, scoring="recall", cv=CV)` | Prueba todas las combinaciones de hiperparámetros con 5 pliegues estratificados y elige la de mayor **Recall**, porque el FN es el error más caro. |
| 4 | `notebooks/02_supervisado.ipynb`, celda 31 | `prob_cv = cross_val_predict(clone(mejor_modelo), X_train, y_train, cv=CV, method="predict_proba")[:, 1]` | Probabilidades "fuera de pliegue": cada paciente lo evalúa un modelo que no lo vio. Con ellas se elige el umbral 0.16 sin usar la prueba. |
| 5 | [src/motor_reglas.py:58](../src/motor_reglas.py#L58) | `OPERADORES = {">": operator.gt, ">=": operator.ge, ...}` | Traduce el texto del JSON a una función de Python. Evita `eval()`, que ejecutaría código arbitrario. |
| 6 | [src/fusion_hibrida.py:105](../src/fusion_hibrida.py#L105) | `puntuacion = w * prob_ml + (1 - w) * confianza_reglas` | La fusión híbrida: el 60 % del peso es el modelo y el 40 % la regla de mayor confianza. w = 0.6 se eligió por F1 en CV. |
| 7 | [src/fusion_hibrida.py:117](../src/fusion_hibrida.py#L117) | `if override or puntuacion >= UMBRAL_ROJA: nivel = ROJA` | Override de seguridad: una regla crítica (≥ 0.90) fuerza ROJA aunque el modelo dé una probabilidad baja. El conocimiento experto protege contra los FN del modelo. |
| 8 | [src/q_learning_triaje.py:249](../src/q_learning_triaje.py#L249) | `Q[s, a] += alpha * (r + gamma * np.max(Q[s_sig]) - Q[s, a])` | La ecuación de Bellman: corrige Q con el error de diferencia temporal (lo que pasó menos lo que se esperaba). |
| 9 | `notebooks/05_cnn_radiografias.ipynb`, celda 14 | `nn.Conv2d(entrada, salida, kernel_size=3, padding=1)` → `nn.BatchNorm2d` → `nn.ReLU()` → `nn.MaxPool2d(kernel_size=2)` | Un bloque convolucional: filtros 3×3 que aprenden patrones, normalización, no linealidad y reducción a la mitad. Se repite 3 veces (32, 64 y 128 filtros): 64 → 32 → 16 → 8 píxeles. |
| 10 | `notebooks/05_cnn_radiografias.ipynb`, celda 16 | `criterio = nn.CrossEntropyLoss(weight=pesos_clase)` | Entropía cruzada ponderada: los pesos son inversos a la frecuencia de cada clase, así que un error en la clase minoritaria (NORMAL) pesa más y la red no se limita a predecir "neumonía". |

**Línea extra (integración), [src/sistema_integrado.py:185](../src/sistema_integrado.py#L185):**
`if ORDEN_NIVEL[nivel] < ORDEN_NIVEL[AMARILLA]: nivel = AMARILLA`. Si la imagen sugiere neumonía
pero R01 no se dispara, el nivel **solo puede subir** (de VERDE a AMARILLA), nunca bajar.

---

## 3. Guion de la demo (15 minutos)

**Antes de empezar:** abrir la terminal en la raíz del repositorio y ejecutar una vez
`python demo_final.py` para tener las salidas en caché. Tener abiertos `resultados/arquitectura.png`
y los notebooks 02 a 05.

| Minuto | Quién | Qué se hace / se dice |
|---|---|---|
| 0:00–1:30 | Luis | **Problema:** el triaje en urgencias, el costo de un FN contra un FP y el objetivo de integrar 5 paradigmas. Aclarar que es un prototipo académico y que el dataset tabular es sintético. |
| 1:30–3:00 | Luis | **Arquitectura** (`resultados/arquitectura.png`): recorrer el flujo de los datos tabulares y la radiografía por los 4 módulos hasta el reporte. |
| 3:00–4:30 | Luis | **Módulo 1:** mostrar `reglas/reglas_experto.json` (R01 y R03), el diccionario `OPERADORES` y por qué no se usa `eval`. Mencionar las 71 pruebas. |
| 4:30–7:00 | Luis | **Módulo 2** (notebook 02): el Pipeline con StandardScaler, GridSearchCV con Recall, la tabla de métricas, la matriz de la SVM, el umbral 0.16 elegido con CV y la tabla de la fusión, diciendo con honestidad que los FN fueron 5 → 6 y los FP 73 → 64. |
| 7:00–8:30 | [COMPAÑERO] | **Módulo 3a** (notebook 03): silueta → k = 4, perfiles de los clústeres, PCA y U-Matrix del SOM; el ARI bajo y por qué los perfiles sí tienen sentido. |
| 8:30–10:00 | [COMPAÑERO] | **Módulo 3b** (notebook 04): definición del MDP, ecuación de Bellman, curva de convergencia, heatmap de la Q-table y política óptima contra la aleatoria (500 contra −236). |
| 10:00–11:30 | [COMPAÑERO] | **Módulo 4** (notebook 05, ejecutado en Colab): arquitectura de la CNN, curvas, matriz de confusión (5 FN, 78 FP) y diferencia entre validación y prueba. |
| 11:30–13:30 | Luis (ejecuta) y [COMPAÑERO] (explica) | **Demo en vivo:** `python demo_final.py`. Leer los 3 reportes: A → VERDE (concordante), B → AMARILLA (imagen indeterminada) y C → ROJA (evidencia convergente). Después, un paciente que pida el docente:<br>`python demo_final.py --fiebre 39 --edad 40 --presion_sistolica 125 --presion_diastolica 80 --bmi 24 --glucosa 100 --tos_seca si --imagen normal_clara.png`<br>Muestra la **discrepancia** (R01 sí, placa normal): el nivel no baja. Si el docente pide otra imagen, enseñar el aviso. |
| 13:30–14:30 | [COMPAÑERO] | **Ética:** datos sintéticos, variables ausentes (sexo, nivel socioeconómico), imágenes pediátricas de un solo hospital, umbral bajo que puede saturar urgencias y que el sistema es apoyo y no sustituto del médico. |
| 14:30–15:00 | Luis | **Cierre:** qué aporta cada paradigma, `python -m pytest` (147 pasan, 4 se saltan) y trabajo futuro. Abrir preguntas. |

**Si algo falla en vivo:** los reportes ya están guardados en `resultados/reportes_demo.txt`, y
los notebooks conservan sus salidas.
