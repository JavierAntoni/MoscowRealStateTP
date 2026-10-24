# Predecir alquileres en Moscú: cuando el modelo simple gana

*Guion de apoyo para la defensa oral (15 min). Léelo mientras avanzan las slides.*

---

## 1. Introducción: El Desafío Moscú

Predecir cuánto cuesta alquilar un departamento en Moscú parece sencillo hasta que miras los datos. Tres cosas lo complican:

* **Monocentrismo:** la ciudad es una diana. El precio cae radialmente desde el Kremlin, pero no en línea recta.
* **Inflación:** entre 2021 y 2026 el mercado se mueve, y un modelo que no entienda el tiempo envejece rápido.
* **Datos ruidosos:** variables con valores imposibles (hasta **966 minutos** al metro) y una columna que, sin que nadie lo avise, contiene la respuesta.

**Objetivo de negocio:** una herramienta que ayude a un propietario a fijar un precio justo y a un inversor a valorar un departamento.

> **Métrica de éxito:** **MAPE ≈ 7%**, medido en un **test ciego de 6 meses futuros** (oct 2025 – abr 2026).

---

## 2. El Pipeline: Una Carrera de Relevos

Cinco corredores, cada uno recibe el testigo del anterior y nadie corre antes de tiempo:

| # | Etapa | Su misión |
| --- | --- | --- |
| 1 | **Limpieza** | Auditar y dejar datos confiables |
| 2 | **EDA** | Investigar sin tocar nada y dictar reglas |
| 3 | **Preprocesamiento** | Cortar el tiempo y traducir los datos a matemáticas |
| 4 | **Selección** | Torneo de modelos |
| 5 | **Entrenamiento y diagnóstico** | El examen final, registrado en MLflow |

> **Regla de oro:** el conjunto **Test** permanece bajo llave hasta la etapa 5. Se abre **una sola vez**.

---

## 3. Capítulos 1 y 2: Limpieza y EDA (Los Hallazgos)

> Los gráficos de EDA están en la carpeta `reports/figures` del repositorio.

Trabajamos con **20,000 anuncios × 23 columnas**, con el archivo protegido por una huella SHA-256 para garantizar que nadie lo alterara entre etapas. Y lo primero que sorprendió fue lo limpio que estaba: cero nulos, cero duplicados.

### La Fuga de Datos: `rent_per_sqm`

El EDA descubrió que `rent_per_sqm` es exactamente **alquiler ÷ área** en el 100% de los registros. Su correlación con el target es de **0.89**, pero eso es una identidad matemática.

Usarla habría dado un R² espectacular y un modelo **inútil**: en producción nadie conoce el alquiler antes de predecirlo. Excluirla no es una opción técnica, es un asunto **ético y metodológico**.

> **Ver en:** VSCode (EDA) - `06_leakage_and_metro_diagnostics.png`
> **Insight de negocio:** Una línea perfecta no es un buen modelo, es una trampa: la variable contiene la respuesta que queremos predecir.

### El Misterio del Metro

`metro_distance_min` y `to_center_km` se parecen demasiado (**r = 0.904**), y el metro agrega problemas propios: valores físicamente imposibles y estaciones que aparecen **en los 11 okrugs**, algo inviable en una ciudad real.

Decisión: se eliminaron `metro_station` y `metro_line`. La distancia en minutos se conservó, pero tratada con splines, para que el modelo decida cuánto aporta sobre la distancia al centro.

### La Geografía Manda

Moscú es monocéntrica y el **barrio** es el predictor categórico más fuerte (**η² = 0.60**: explica cerca del 60% de la varianza del precio). El `okrug` quedó fuera: es casi un duplicado del `district` (**V de Cramér = 0.997**).

> **Ver en:** VSCode (EDA) - mapas espaciales de precio y de okrug *(carpeta `reports/figures`)*
> **Insight de negocio:** El precio decae desde el centro como ondas en el agua, y el barrio concreto pesa más que la zona administrativa.

### El Target y su lente logarítmica

El alquiler tiene cola derecha larga (asimetría **1.82**, curtosis **5.57**). Con `log1p` baja a **-0.14** y **0.22**. Así el modelo trata cada error como porcentual: un 7% de error en un estudio barato pesa igual que en un penthouse.

> **Ver en:** VSCode (EDA) - `01_target_distribution.png`
> **Insight de negocio:** Sin el logaritmo, el modelo se obsesionaría con el 1% de lujo y descuidaría al mercado masivo.

### La Poda y la Ingeniería: ¿Qué pasó con las 23 columnas y por qué?

No todas las columnas llegaron al modelo de la misma forma. Aquí el inventario completo de decisiones sobre las variables originales:

| Variable Original | Acción / Motivo | Lección Aprendida (Justificación de Negocio/Estadística) |
| --- | --- | --- |
| `id` | **Descartar** (Metadatos) | Identificador único del anuncio, sin información inmobiliaria predictiva útil. |
| `date_posted` | **Transformar** (Derivar) | Se convierte en tiempo continuo (`t_years`) con Splines + PCA (`time__pca`) para capturar la inflación desde 2021 sin extrapolar subidas irreales a futuro. |
| `district` | **Transformar** (Target Encoding) | 129 barrios codificados con validación cruzada interna (KFold=5, Ridge $\alpha=1.0$); captura el prestigio puro del distrito ($\eta^2 = 0.6044$) descontando el tamaño. |
| `okrug` | **Descartar** (Redundancia) | Dependencia casi perfecta con `district` (V de Cramér = 0.997). Cada barrio pertenece a un solo okrug; dice exactamente lo mismo. |
| `lat` | **Incluir** (Espacial) | Coordenada de latitud; captura gradientes geográficos residuales norte-sur. |
| `lon` | **Incluir** (Espacial) | Coordenada de longitud; complementa la ubicación espacial este-oeste. |
| `total_area` | **Transformar** (Splines + PCA) | B-splines + PCA capturan su relación convexa no lineal con el alquiler (el precio por m² decae en superficies grandes). |
| `rooms` | **Descartar** (Redundancia) | Correlación de $r = 0.88$ con `total_area`. El tamaño total en m² ya cuenta la historia de la capacidad mucho mejor. |
| `floor` | **Transformar** (Derivar) | Se descarta el piso suelto y se deriva `floor_ratio` (`floor / total_floors`), porque no es lo mismo el piso 5 de 5 que el 5 de 25. |
| `total_floors` | **Incluir** (Edilicia) | Describe la altura total de la torre y complementa la proporción vertical (`floor_ratio`). |
| `building_year` | **Transformar** (Derivar) | Se deriva `building_age` para representar la antigüedad real del edificio al momento del anuncio. |
| `building_type` | **Transformar** (One-Hot) | One-Hot Encoding (`drop='first'`); distingue el impacto en precio de tipologías constructivas (ej. *Stalin* +2.80% vs *Khrushchev* -7.39% respecto a *brick*). |
| `renovation` | **Transformar** (One-Hot) | One-Hot Encoding (`drop='first'`); refleja la calidad interior (ej. *designer* +9.91% y *euro* +7.22% frente a *cosmetic*). |
| `furnished` | **Incluir** (Equipamiento) | Booleana; captura el plus de valor por entregar el departamento amoblado (+8.15% en rublos). |
| `pets_allowed` | **Incluir** (Contractual) | Booleana; representa una condición contractual relevante con efecto estadísticamente significativo (-2.62%). |
| `deposit_months` | **Incluir** (Garantía) | Incorpora los meses de depósito exigidos como condición financiera de entrada. |
| `metro_station` | **Descartar** (Ruido/Inconsistencia) | Estaciones asignadas caóticamente en los 11 okrugs (distritos opuestos). Físicamente imposible en la geografía real. |
| `metro_line` | **Descartar** (Ruido/Inconsistencia) | Presenta las mismas inconsistencias de asignación geográfica que las estaciones de metro. |
| `metro_distance_min` | **Transformar** (Log/Splines + PCA) | Proxy ruidoso de distancia al centro ($r = 0.904$, valores de hasta 966 min); tratada con log/splines + PCA aportó el salto final de rendimiento en la ablación. |
| `to_center_km` | **Transformar** (Splines + PCA) | B-splines + PCA modelan la caída radial no lineal del precio desde el Kremlin sin sufrir multicolinealidad severa. |
| `monthly_rent_rub` | **Transformar** (Objetivo `log1p`) | Es el target a predecir; aplicar `log1p` corrige la asimetría (de 1.820 a -0.136), doma atípicos de lujo y estabiliza la varianza (homocedasticidad). |
| `rent_per_sqm` | **Descartar** (Fuga de datos) | Es exactamente `monthly_rent_rub / total_area` ($r = 0.893$). Usarla es hacer trampa porque contiene la respuesta que queremos predecir. |
| `dq_flags` | **Descartar** (Metadatos) | Banderas de auditoría interna (ej. `building_year_after_posting` en el 1.70% de filas), no una característica válida para tasar en producción. |

## 4. Capítulo 3: Preprocesamiento (La Ingeniería)

Aquí se ganó la partida. Tres decisiones clave:

### El Corte Temporal (80/10/10)

Ordenamos por fecha: **Train** (ene 2021 – mar 2025, 16,012 filas), **Valid** (mar – oct 2025, 1,995) y **Test** (oct 2025 – abr 2026, 1,993).

**La línea de tiempo del modelo:**

```text
[Ene 2021 -------------------------- Mar 2025] [Mar 2025 - Oct 2025] [Oct 2025 - Abr 2026]
[            TRAIN (Aprende)                 ] [   VALID (Ajusta)  ] [ TEST (Examen Ciego) ]
[            16,012 filas                    ] [    1,995 filas    ] [    1,993 filas      ]
```

Un K-Fold aleatorio habría mezclado futuro y pasado: el modelo "vería" precios de 2026 para predecir 2025. Con corte temporal, la pregunta es la real: **¿cómo predigo meses que aún no existen?**

### Splines + PCA

El precio no cae en línea recta al alejarse del centro, y 100 m² no cuestan el doble que 50 m². Por eso usamos **B-splines** sobre distancia al centro, área y metro, y **PCA** para que las curvas resultantes no se pisen entre sí.

El efecto en colinealidad es medible:

> Número de condición: **43.84 → 10.41**. VIF máximo tras el pipeline: **8.01** (de 9.05 en bruto).

El tiempo recibió el mismo trato: una curva que sigue la inflación y se aplana al final de los datos conocidos, para no inventar subidas futuras.

### Target Encoding de 129 distritos

Un one-hot de 129 barrios habría disparado la dimensionalidad. En su lugar, cada barrio recibe un "valor de prestigio" calculado **solo con Train**, con validación cruzada interna (5 folds) y regularización Ridge, descontando el efecto de tamaño y tipo de edificio. Así se evita que un barrio parezca caro solo porque tiene departamentos grandes.

> **Ver en:** VSCode (EDA) - `05_key_bivariate_interactions.png`
> **Insight de negocio:** La curva convexa del área y la caída logarítmica de la distancia son la prueba visual de por qué una línea recta fallaría.

---

## 5. Capítulo 4: El Torneo y el Giro Inesperado

### Los 5 candidatos

Todos de la familia lineal, evaluados con validación temporal (`TimeSeriesSplit`) y comparados en Valid:

| Modelo | RMSE log (Valid) | MAPE (Valid) | R² RUB (Valid) |
| --- | --- | --- | --- |
| **LinearRegression** | **0.08561** | **6.84%** | **0.9711** |
| ElasticNet | 0.08566 | 6.84% | 0.9710 |
| Lasso | 0.08571 | 6.84% | 0.9710 |
| Ridge | 0.08583 | 6.85% | 0.9709 |
| Huber | 0.08605 | 6.86% | 0.9707 |

### El giro: la regresión lineal pura ganó

Fue casi un **empate técnico**: la diferencia entre el primero y el último está en la tercera cifra decimal. Y justamente eso es lo importante. Cada sofisticación tenía una razón de ser, y ninguna aportó nada:

* **Ridge y ElasticNet** corrigen multicolinealidad dañina. Tras splines + PCA, ya no la había.
* **Lasso** apaga variables inútiles. El pipeline ya había filtrado las suyas.
* **Huber** protege contra atípicos. El `log1p` ya los había domado.

> **La lección:** la complejidad no estaba en el modelo, estaba en las **features**. Cuando la ingeniería de variables hace bien su trabajo, el modelo puede ser simple. **Más complejo no significó mejor.**

*(Nota para preguntas: en CV temporal Ridge salió mejor que la lineal, 0.113 vs 0.197, porque la CV entrena con ventanas más cortas. La decisión se tomó en Valid, que simula mejor el despliegue real.)*

---

## 6. Capítulo 5: Resultados y Diagnóstico (La Prueba de Fuego)

### Las métricas, traducidas

| Métrica | Train | Valid | **Test** |
| --- | --- | --- | --- |
| R² (log) | 0.9763 | 0.9749 | **0.9731** |
| RMSE (RUB) | 4,951 | 5,312 | **5,532** |
| MAPE | 6.82% | 6.84% | **7.01%** |
| Aciertos ±10% | 75.5% | 75.0% | **74.3%** |
| Aciertos ±20% | 98.3% | 98.8% | **99.1%** |

> **En lenguaje de negocio:** el error promedio es de **~7%**. **3 de cada 4 predicciones (74.3%) caen a menos de ±10% del precio real**, y **prácticamente todas (99.1%) a menos de ±20%**.

Train, Valid y Test están muy próximos. El ratio de sobreajuste es **1.051** (RMSE Test / Train), muy lejos del umbral de alerta de 1.25.

### Cómo sabemos que podemos confiar en el modelo

**Capacidad predictiva**
> **Ver en:** MLflow (diagnóstico) - `05_real_vs_predicho_valid_vs_test.png`
> **Insight de negocio:** Los puntos pegados a la diagonal indican que el modelo captura la dinámica real del mercado; fijar el precio con él es apostar sobre terreno firme.

**Residuos sin sesgo**
La media de los errores está cerca de cero y son casi simétricos (asimetría **-0.084** en Valid y **-0.031** en Test).
> **Ver en:** MLflow (diagnóstico) - `01_histograma_residuos_valid_vs_test.png`
> **Insight de negocio:** Sin sesgo sistemático: el modelo no castiga a los departamentos de lujo ni regala los baratos.

**Misma confianza en todo el rango de precios**
Breusch-Pagan no rechaza varianza constante (p = **0.70** en Valid, **0.19** en Test), y no hay "efecto embudo".
> **Ver en:** MLflow (diagnóstico) - `04_residuo_vs_ajustado_valid_vs_test.png` y `03_scale_location_valid_vs_test.png`
> **Insight de negocio:** La línea plana implica un mismo margen de error para un estudio barato que para un penthouse.

**Normalidad (con matices)**
El QQ-plot sigue la diagonal en el centro y se separa levemente en las colas. Con n ≈ 2,000, Jarque-Bera es muy sensible y en Test rechaza normalidad estricta (p = 0.0001), pero la magnitud de la desviación es pequeña.
> **Ver en:** MLflow (diagnóstico) - `02_qqplot_valid_vs_test.png`
> **Insight de negocio:** El grueso del mercado está bien modelado; lo que se desvía son los casos atípicos extremos.

**Sin sobreajuste**
> **Ver en:** MLflow (diagnóstico) - `07_curva_aprendizaje_estilo_original.png` y `07b_curva_aprendizaje_fuera_de_tiempo.png`
> **Insight de negocio:** Train y validación convergen: el modelo aprendió patrones generalizables, no memorizó anuncios.

**Estabilidad en el tiempo**
El sesgo por trimestre se mueve apenas entre **-0.0175 y +0.0274**, y Durbin-Watson está en **1.99** (Valid) y **1.87** (Test).
> **Ver en:** MLflow (diagnóstico) - `06_residuos_en_el_tiempo_valid_vs_test.png`
> **Insight de negocio:** El modelo no se descalibra mes a mes, así que basta un reentrenamiento periódico, no constante.

> **Honestidad:** en Test el modelo subestima ligeramente (sesgo de **+1,315 RUB**, frente a -7 en Train). Es pequeño, pero es la razón por la que recomendamos monitoreo.

> **Nota de rigor matemático (Duan Smearing):** Como el modelo predice sobre `log1p(y)`, aplicar una exponencial directa ($\exp(\hat{y}_{log}) - 1$) subestimaría sistemáticamente el valor esperado en rublos (desigualdad de Jensen). Para corregirlo sin asumir normalidad estricta en las colas, aplicamos el estimador de **Duan Smearing** ($\hat{y}_{RUB} = \exp(\hat{y}_{log}) \times S - 1$, con $S = 1.0035006$ calculado sobre los residuos de entrenamiento), garantizando predicciones insesgadas en la escala monetaria real.

### Interpretabilidad: ¿Qué determina el precio?

Al ser lineal, podemos explicarle a un propietario por qué su departamento vale lo que vale:

1. **El barrio** es el driver #1 (coeficiente estandarizado **+0.258**).
2. **El tamaño**, con rendimientos decrecientes (componente `total_area` **-0.184**).
3. **La distancia al centro**, vía splines.
4. **La renovación y el equipamiento:**

> Renovación de diseñador: **+9.9%**. Amoblado: **+8.2%**. Euro-renovación: **+7.2%**. Edificio Khrushchev: **-7.4%**. Edificio panel: **-5.4%**.

> **Ver en:** MLflow (diagnóstico) - `08_coeficientes_top20.png` y `09_vif_todas_las_variables.png`
> **Insight de negocio:** El barrio manda, y los coeficientes son estables: solo 3 variables de spline tienen VIF moderado (máx. 8.01), ninguna en zona severa.

### Prueba de que la ingeniería valió la pena (Ablación)

Reconstruimos el modelo por pasos y medimos el RMSE en Valid:

| Paso | Features | RMSE log (Valid) |
| --- | --- | --- |
| Baseline | 27 | 0.1452 |
| + Tiempo (spline) | 35 | 0.1280 |
| + Spline de área | 43 | 0.1247 |
| **+ Distancia/metro con spline (final)** | 56 | **0.0856** |

> **Ver en:** `reports/ablation_report.md` - `07_before_after.png`
> **Insight de negocio:** Cada decisión de ingeniería redujo el error; el último bloque lo recortó casi un 31%. También descartamos Box-Cox (0.0923), porque `log1p` ya era suficiente.

---

## 7. Limitaciones y Lecciones Aprendidas

### Limitaciones

* **Datos posiblemente sintéticos.** 20,000 registros sin un solo nulo ni duplicado es inusual en datos de scraping. Las métricas son buenas **sobre estos datos**; no podemos garantizar que se mantengan en un mercado real.
* **El metro es un proxy ruidoso.** Al descartar estación y línea perdimos la micro-localización (estar a dos cuadras de una estación concreta). El barrio mitiga esto, pero no lo reemplaza.
* **Un modelo lineal no extrapola shocks.** Ante una hiperinflación, subestimaría precios. Se requiere reentrenamiento periódico con ventana móvil y monitoreo del sesgo mensual.

### Lecciones

1. **Entender antes de modelar:** la fuga de `rent_per_sqm` y el caos del metro se detectaron en el EDA, antes de que contaminaran cualquier resultado.
2. **Features bien hechas vencen a la caja negra:** con splines, PCA y target encoding, un modelo lineal alcanzó **R² 0.973** y **MAPE 7%**, con **interpretabilidad total**. No probamos XGBoost o LightGBM; lo que sí demostramos es que no hacían falta para un rendimiento suficiente.
3. **Validar en el tiempo, no al azar:** el único test honesto es el que mira hacia adelante.

---

## 8. Cierre

> *"Gran parte de la precisión de este modelo no vino del algoritmo, sino de las horas invertidas antes de entrenarlo: entender qué decía cada columna, cuál mentía y cuál repetía lo que otra ya contaba. Antes de elegir un modelo, entiende tus datos."*

**Gracias. ¿Preguntas?**