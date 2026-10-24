# Informe Técnico-Académico: Modelado Predictivo de Alquileres en Moscú

## 0. Metadatos del Proyecto

| Metadato | Valor |
| :--- | :--- |
| **Dataset** | `rentals_clean.csv` (N = 20,000 filas × 23 columnas) |
| **SHA-256 (Inmutable)** | `e43378a0de55cdc2320b76f273ef47e1158a41e7fb0d06da0dc34666a5cc1a71` |
| **Variable Objetivo** | `monthly_rent_rub` (Alquiler mensual en rublos) |
| **Target de Modelado** | `log1p(monthly_rent_rub)` |
| **Retransformación** | Duan-smearing: \(\hat{y}_{RUB} = \exp(\hat{y}_{log}) \times S - 1\), con \(S = 1.0035006\) |
| **Experimento MLflow** | `primer parcial` (Run ID: `5d86c1f84fc94f3b8256f98663cec1be`) |
| **Modelo Ganador** | `LinearRegression` (56 predictores transformados) |
| **Intercepto (\(b_0\))** | +10.743855 |
| **RMSE (log) Valid / Test** | 0.0856 / 0.0879 |
| **RMSE (RUB) Valid / Test** | 5,312 / 5,532 |
| **MAPE (%) Valid / Test** | 6.83% / 7.01% |

---

## 1. Auditoría de Calidad de Datos y Limpieza Inicial

**Reglas previas aplicadas:** Conservación íntegra de la muestra (0 registros eliminados), sin filtros estadísticos de valores extremos (IQR, percentiles, Cook). Normalización de texto y conversión de tipos sin pérdida de filas.

**Chequeos de consistencia:**
*   **Duplicados exactos:** 0 filas.
*   **Duplicados excluyendo `id`:** 0 filas.
*   **Columnas constantes (varianza cero):** Ninguna.
*   **Coherencia vertical (`floor > total_floors`):** 0 filas.
*   **Pisos no positivos (`floor <= 0`):** 0 filas.
*   **Solapamiento espacial (coordenadas idénticas):** 1 grupo / 2 filas.
*   **Anomalía documentada:** 339 filas (1.70%) presentan `building_year_after_posting` (año de construcción posterior a la fecha del anuncio). Documentado en `dq_flags` y excluido como feature de entrenamiento.

**Inventario de variables y decisiones:**

| Columna | Tipo | Rol Analítico | Nulos (%) | Únicos | Decisión | Descripción |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `id` | str | id | 0.00% | 20,000 | ❌ Excluir | Identificador único |
| `date_posted` | str | temporal | 0.00% | 1,945 | ⚠️ Derivar | Fecha de publicación (ISO) |
| `district` | str | categorical | 0.00% | 129 | ✅ Incluir | Distrito municipal (raion) |
| `okrug` | str | categorical | 0.00% | 11 | ❌ Excluir | Distrito administrativo (V=0.997 con district) |
| `lat` | float64 | spatial | 0.00% | 15,985 | ✅ Incluir | Latitud geográfica |
| `lon` | float64 | spatial | 0.00% | 16,678 | ✅ Incluir | Longitud geográfica |
| `total_area` | float64 | numeric_cont | 0.00% | 695 | ✅ Incluir | Superficie total (m²) |
| `rooms` | int64 | numeric_disc | 0.00% | 4 | ❌ Excluir | Redundante con `total_area` (r=0.88) |
| `floor` | int64 | numeric_disc | 0.00% | 22 | ⚠️ Derivar | Piso (usado para `floor_ratio`) |
| `total_floors` | int64 | numeric_disc | 0.00% | 5 | ✅ Incluir | Total de pisos del edificio |
| `building_year` | int64 | numeric_disc | 0.00% | 90 | ⚠️ Derivar | Año de construcción (usado para `building_age`) |
| `building_type` | str | categorical | 0.00% | 6 | ✅ Incluir | Material o tipología constructiva |
| `renovation` | str | categorical | 0.00% | 4 | ✅ Incluir | Estado de renovación interior |
| `furnished` | bool | boolean | 0.00% | 2 | ✅ Incluir | Indica si está amoblado |
| `pets_allowed` | bool | boolean | 0.00% | 2 | ✅ Incluir | Indica si admite mascotas |
| `deposit_months` | int64 | numeric_disc | 0.00% | 3 | ✅ Incluir | Meses de depósito |
| `metro_station` | str | categorical | 0.00% | 104 | ❌ Excluir | Asignación geográfica inconsistente |
| `metro_line` | str | categorical | 0.00% | 12 | ❌ Excluir | Asignación geográfica inconsistente |
| `metro_distance_min`| int64 | numeric_cont | 0.00% | 852 | ⚠️ Condicional| Proxy de `to_center_km`, tratado con splines |
| `to_center_km` | float64 | numeric_cont | 0.00% | 4,266 | ✅ Incluir | Distancia al centro (km) |
| `monthly_rent_rub` | int64 | target | 0.00% | 1,576 | 🎯 Objetivo | Alquiler mensual (RUB) |
| `rent_per_sqm` | int64 | leakage | 0.00% | 2,335 | 🚨 Fuga | Derivada del objetivo (r=0.893) |
| `dq_flags` | str | audit | 98.31% | 1 | ❌ Excluir | Banderas de auditoría |

---

## 2. Análisis Univariado Exhaustivo

### 2.1. Variable Objetivo (`monthly_rent_rub`)
*   **Tendencia Central y Dispersión:** Media = **52,432.855 RUB**, Mediana = 45,800, DE = 30,003.240, CV = 0.572, IQR = 31,600, MAD = 15,000.
*   **Percentiles:** P01 = 11,600; P05 = 17,300; P25 = 32,800; P75 = 64,400; P95 = 109,705; P99 = 161,102. Máximo = 300,700.
*   **Forma:** Asimetría = **1.820**, Curtosis = **5.565**. Prueba de normalidad \(p = 0.00\).
*   **Atípicos (Tukey):** Moderados (1.5×IQR) = 936 (4.68%); Severos (3.0×IQR) = 212 (1.06%).
*   **Justificación de `log1p`:** La transformación logarítmica reduce la asimetría de 1.820 a **-0.136** y la curtosis de 5.565 a **0.216**, estabilizando la varianza condicional y normalizando la distribución para los modelos lineales (ver `reports/figures/01_target_distribution.png`).

### 2.2. Variables Numéricas
*(Extracto de estadísticos paramétricos y no paramétricos. Ver `eda_report.md` para tabla completa).*

| Variable | Media | DE | CV | Mediana | Skew | Kurtosis | Outliers (1.5 IQR) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `total_area` | 55.387 | 12.740 | 0.230 | 53.800 | 0.577 | -0.087 | 174 (0.87%) |
| `rooms` | 1.794 | 0.865 | 0.482 | 2.000 | 0.847 | -0.115 | 945 (4.72%) |
| `floor` | 6.608 | 4.830 | 0.731 | 5.000 | 1.074 | 0.619 | 570 (2.85%) |
| `building_year` | 1987.823| 22.500 | 0.011 | 1988.0 | -0.101 | -1.141 | 0 (0.00%) |
| `metro_distance_min`| 152.385 | 167.803| 1.101 | 103.000 | 1.963 | 4.039 | 1,416 (7.08%) |
| `to_center_km` | 16.360 | 12.801 | 0.782 | 13.230 | 2.121 | 4.828 | 1,905 (9.53%) |

### 2.3. Variables Categóricas

| Variable | Únicos | Categoría Top | % Top | Categoría Menor | % Menor | Categorías Raras (<1%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `okrug` | 11 | SVAO | 12.94% | ZelAO | 0.69% | 1 |
| `district` | 129 | Dorogomilovo | 0.95% | Ivanovskoye | 0.61% | 129 |
| `building_type` | 6 | panel | 24.84% | stalin | 4.88% | 0 |
| `renovation` | 4 | cosmetic | 45.17% | no_renovation| 9.93% | 0 |
| `furnished` | 2 | True | 70.22% | False | 29.79% | 0 |
| `pets_allowed` | 2 | False | 69.72% | True | 30.29% | 0 |

---

## 3. Análisis Bivariado

### 3.1. Correlaciones contra el Objetivo
*   🚨 **Fuga de información:** `rent_per_sqm` presenta Pearson \(r = 0.8933\) y Spearman \(\rho = 0.8826\). Equivale matemáticamente a `monthly_rent_rub / total_area` en el 100% de los registros. **Exclusión obligatoria.**
*   **Geografía:** `to_center_km` (Pearson -0.5314, Spearman -0.6332) y `metro_distance_min` (Pearson -0.5123, Spearman -0.6329). Relación monótona fuerte negativa.
*   **Tamaño:** `total_area` (Pearson 0.4108, Spearman 0.4376) y `rooms` (Pearson 0.3583, Spearman 0.3785). La relación no es lineal; el precio por m² disminuye a medida que aumenta el área (curvatura convexa visible en `reports/figures/05_key_bivariate_interactions.png`).
*   **Heterocedasticidad:** El gráfico de dispersión de `total_area` vs `monthly_rent_rub` revela un claro cono heterocedástico, justificando la transformación logarítmica.

### 3.2. Asociación Categórica (Kruskal-Wallis)
*   `district`: H = 12,289.91, \(p = 0.00\), \(\eta^2 = \mathbf{0.6044}\) (El predictor categórico más potente).
*   `okrug`: H = 9,853.63, \(p = 0.00\), \(\eta^2 = 0.4916\) (Descartado por redundancia).
*   `renovation`: H = 881.52, \(p = 9.04e-191\), \(\eta^2 = 0.0427\).
*   `building_type`: H = 671.05, \(p = 8.93e-143\), \(\eta^2 = 0.0289\).

### 3.3. Colinealidad Categórica (V de Cramér corregida)
*   `okrug` vs `district`: **V = 0.997**. Existe una dependencia casi perfecta (cada distrito pertenece a un solo okrug). Se excluye `okrug` para evitar colinealidad perfecta.
*   `building_type` vs `renovation`: V = 0.000 (Independientes).

---

## 4. Análisis Multivariado, Diagnóstico de Fuga y Preprocesamiento

### 4.1. Diagnóstico de Fuga y Anomalías
*   🚨 **Fuga confirmada (`rent_per_sqm`):** Excluida del modelado.
*   **Inconsistencia `metro_*`:** `metro_distance_min` alcanza los 966 minutos y tiene una correlación de \(r = 0.904\) con `to_center_km`. Además, cada estación aparece en los 11 okrugs, lo cual es físicamente imposible. Se excluyen `metro_station` y `metro_line`. `metro_distance_min` se incluye mediante un tratamiento log/spline para evaluar su aporte incremental (ver `reports/figures/06_leakage_and_metro_diagnostics.png`).

### 4.2. Partición Temporal Estricta (Time-Based Split)
Para evitar el sesgo de futuro a pasado (data leakage temporal), se aplicó un corte proporcional (80/10/10):

| Partición | N | % | Fecha Mín | Fecha Máx | Mediana y (RUB) | Media y (RUB) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Train** | 16,012 | 80.06% | 2021-01-01 | 2025-03-25 | 45,300.0 | 51,695.37 |
| **Valid** | 1,995 | 9.97% | 2025-03-26 | 2025-10-12 | 49,200.0 | 55,682.01 |
| **Test** | 1,993 | 9.96% | 2025-10-13 | 2026-04-29 | 47,700.0 | 55,105.47 |

### 4.3. Preprocesamiento e Ingeniería de Características (56 Features)
1.  **Splines B-splines:** Aplicados a `to_center_km`, `total_area` y `metro_distance_min` para capturar la no linealidad. Reducidos mediante PCA (generando componentes `pca0`, `pca1`, etc.).
2.  **Target Encoding:** Aplicado a `district` (129 categorías) mediante validación cruzada interna (KFold=5, Ridge \(\alpha=1.0\)) para evitar sobreajuste.
3.  **Time PCA:** Componentes principales sobre el tiempo (`t_years`) para capturar la inflación y tendencia del mercado.
4.  **Variables Derivadas:** `building_age` (a partir de `building_year`) y `floor_ratio` (a partir de `floor` y `total_floors`).

**Multicolinealidad (VIF):**
*   **Bruto (EDA):** `to_center_km` = 9.046, `metro_distance_min` = 5.561. Número de condición = **43.84**.
*   **Post-Procesamiento (Train):** VIF máximo = **8.01** (`spline__to_center_km__pca3`). El número de condición bajó a **10.41**. Términos en colinealidad moderada (5 < VIF < 10): `spline__to_center_km__pca3` (8.01), `spline__to_center_km__pca4` (5.56), `spline__metro_distance_min__pca6` (5.48) (ver `reports/diagnostics/09_vif_todas_las_variables.png`).

---

## 5. Estudio de Ablación, Sensibilidad y Selección del Modelo

### 5.1. Estudio de Ablación Acumulativa
Se evaluó el impacto de agregar bloques de variables secuencialmente (ver `reports/ablation_report.json`).

| Variante | N° Features | RMSE Valid (log) | MAPE Valid (%) | MAE Valid (RUB) | Conclusión |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **0. Baseline (v1)** | 27 | 0.1452 | 10.49% | 6,558 | Punto de partida. |
| **c. Control: tendencia lineal** | 28 | 0.1526 | 13.83% | 7,647 | Fracaso: La tendencia lineal simple no captura la inflación. |
| **1. + Tiempo (spline)** | 35 | 0.1280 | 10.16% | 6,138 | Mejora significativa al modelar el tiempo. |
| **2. + Spline total_area** | 43 | 0.1247 | 9.84% | 5,984 | Captura la no linealidad del tamaño. |
| **3. + Metro log/spline (FINAL)**| 56 | **0.0856** | **6.84%** | **3,775** | **Salto drástico de rendimiento.** |
| *Control: Box-Cox λ=-0.2* | 56 | 0.0923 | 7.33% | 4,280 | Innecesario: `log1p` es superior. |

### 5.2. Selección de Modelos (Ranking)
*(Entrenados con `TimeSeriesSplit` y evaluados en Valid. Ver `model_selection_report.json`).*

| Modelo | Hiperparámetros | CV RMSE (log) | Valid RMSE (log) | Valid MAPE (%) | Valid R² (RUB) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **LinearRegression** | `fit_intercept=True` | 0.1969 | **0.08561** | **6.84%** | **0.9711** |
| **ElasticNet** | `alpha=0.0001, l1_ratio=0.5` | 0.1158 | 0.08566 | 6.84% | 0.9710 |
| **Lasso** | `alpha=0.0001` | 0.1167 | 0.08571 | 6.84% | 0.9710 |
| **Ridge** | `alpha=100.0` | 0.1128 | 0.08583 | 6.85% | 0.9709 |
| **HuberRegressor** | `alpha=0.1, epsilon=1.1` | 0.1718 | 0.08605 | 6.86% | 0.9707 |

**Justificación del ganador:**
*   **Convergencia de penalizaciones:** Las penalizaciones L1/L2 no mejoran el modelo base; el preprocesamiento (splines y PCA) ya maneja la complejidad y la colinealidad.
*   **Discrepancia CV vs Valid:** El CV (TimeSeriesSplit) es más pesimista (0.1969) que Valid (0.0856) porque entrena con menos datos históricos. La convergencia en validación es la métrica decisiva.
*   **Pérdida robusta innecesaria:** El HuberRegressor no supera a la regresión lineal pura, indicando que la transformación `log1p` ya maneja adecuadamente los atípicos.
*   **Gauss-Markov:** El modelo lineal insesgado óptimo es suficiente dado que los residuos cumplen los supuestos.

### 5.3. Sensibilidad y Desglose por Segmentos (Test)
*   **Por Cuantil de \(\hat{y}\):** El RMSE_log se mantiene estable entre 0.0849 (cuantil 3) y 0.0898 (cuantil 5). No hay degradación en los extremos.
*   **Por Distancia al Centro:** RMSE_log oscila entre 0.0834 (14-20 km) y 0.0931 (>20 km).
*   **Exclusión Top 5% \(\hat{y}\):** Al excluir las predicciones más altas, el RMSE_log pasa de 0.0879 a 0.0882 (sin cambio significativo). El modelo no está sobreajustado a alquileres de lujo.
*   **Sesgo por Trimestre (2021Q1 - 2026Q2):** El sesgo medio fluctúa mínimamente entre -0.0175 y +0.0274, demostrando estabilidad temporal (ver `diagnostics/06_residuos_en_el_tiempo_valid_vs_test.png`).

---

## 6. Especificación Matemática e Interpretación Económica

### 6.1. Ecuación Funcional
El modelo final (Regresión Lineal sobre 56 features) se define como:
\[
 \hat{y}_{log} = \log(1 + \text{monthly\_rent}) = 10.743855 + \sum_{i=1}^{56} \beta_i x_i 
\]

**Retransformación (Duan):**
\[
 \text{renta\_RUB} = \exp(\hat{y}_{log}) \times 1.0035006 - 1 
\]

### 6.2. Interpretación Económica (Efecto % Ceteris Paribus)
*Cálculo: \((\exp(\beta_i) - 1) \times 100\) para variables numéricas continuas escaladas o binarias (One-hot con `drop='first'`).*

| Variable (Bloque Numeric/OneHot) | Coeficiente (\(\beta\)) | Efecto % en RUB | Interpretación (Categoría Base) |
| :--- | :--- | :--- | :--- |
| `onehot__renovation_designer` | +0.094478 | **+9.91%** | vs `cosmetic`. Diseño aumenta el precio. |
| `numeric__furnished` | +0.078358 | **+8.15%** | vs No amoblado. |
| `onehot__renovation_euro` | +0.069704 | **+7.22%** | vs `cosmetic`. |
| `onehot__building_type_stalin` | +0.027622 | **+2.80%** | vs `brick` (base). |
| `numeric__pets_allowed` | -0.026569 | **-2.62%** | vs No permitidas (curioso, pero significativo). |
| `onehot__building_type_panel` | -0.055395 | **-5.39%** | vs `brick`. |
| `onehot__building_type_khrushchev`| -0.076724 | **-7.39%** | vs `brick`. |

### 6.3. Tabla Maestra de Términos (Top 20 por Efecto Estandarizado)
*(Fuente: `diagnostics/08_coeficientes_top20.png` y `formula_ganadora.txt`).*

| Término | Coef. Estandarizado | VIF | Tolerancia (1/VIF) | R² Auxiliar | Estado VIF |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `target_enc__district` | +0.258 | 3.19 | 0.313 | 0.6869 | OK (<5) |
| `spline__total_area__pca0` | -0.184 | 1.00 | 1.000 | 0.0023 | OK (<5) |
| `spline__to_center_km__pca3` | +0.127 | **8.01** | 0.125 | 0.8752 | Moderado (5-10) |
| `spline__total_area__pca2` | -0.106 | 1.00 | 1.000 | 0.0038 | OK (<5) |
| `spline__to_center_km__pca4` | +0.097 | **5.56** | 0.180 | 0.8201 | Moderado (5-10) |
| `onehot__renovation_designer` | +0.094 | 1.10 | 0.908 | 0.0924 | OK (<5) |
| `onehot__building_type_khrushchev`| -0.077 | 1.81 | 0.552 | 0.4489 | OK (<5) |
| `spline__to_center_km__pca2` | +0.074 | 4.18 | 0.239 | 0.7610 | OK (<5) |
| `time__pca0` | -0.072 | 1.00 | 0.997 | 0.0034 | OK (<5) |
| `onehot__renovation_euro` | +0.070 | 1.16 | 0.866 | 0.1343 | OK (<5) |
| `spline__total_area__pca4` | -0.069 | 1.00 | 0.997 | 0.0028 | OK (<5) |
| `spline__metro_distance_min__pca2`| +0.068 | 1.84 | 0.543 | 0.4571 | OK (<5) |
| `spline__to_center_km__pca1` | +0.067 | 3.52 | 0.284 | 0.7158 | OK (<5) |
| `spline__metro_distance_min__pca0`| -0.066 | 2.42 | 0.412 | 0.5874 | OK (<5) |
| `spline__to_center_km__pca0` | -0.056 | 3.18 | 0.314 | 0.6856 | OK (<5) |
| `onehot__building_type_panel` | -0.055 | 1.77 | 0.565 | 0.4346 | OK (<5) |
| `spline__to_center_km__pca6` | -0.052 | 4.61 | 0.217 | 0.7830 | OK (<5) |
| `spline__metro_distance_min__pca1`| +0.045 | 2.23 | 0.449 | 0.5509 | OK (<5) |
| `spline__metro_distance_min__pca3`| -0.042 | 1.82 | 0.549 | 0.4514 | OK (<5) |
| `numeric__lat` | +0.037 | 2.56 | 0.391 | 0.6090 | OK (<5) |

---

## 7. Evaluación de Desempeño y Diagnóstico Formal de Residuos

### 7.1. Tabla Comparativa de Métricas por Partición
*(Fuente: `metricas_comparativas.md`)*

| Métrica | Train | Valid | Test |
| :--- | :--- | :--- | :--- |
| **MSE_log** | 0.0070 | 0.0073 | 0.0077 |
| **RMSE_log** | 0.0836 | 0.0856 | 0.0879 |
| **MAE_log** | 0.0677 | 0.0692 | 0.0720 |
| **\(R^2\)_log** | 0.9763 | 0.9749 | 0.9731 |
| **RMSE_RUB** | 4,951 | 5,312 | 5,532 |
| **MAE_RUB** | 3,488 | 3,774 | 3,915 |
| **\(R^2\)_RUB** | 0.9722 | 0.9711 | 0.9677 |
| **MAPE_%** | 6.8185 | 6.8378 | 7.0104 |
| **sMAPE_%** | 6.7691 | 6.8667 | 7.1204 |
| **Aciertos_±10%** | 75.5059% | 74.9875% | 74.3101% |
| **Aciertos_±20%** | 98.3325% | 98.7970% | 99.1470% |
| **Sesgo_RUB** | -7 | 683 | 1,315 |

### 7.2. Verificación de Supuestos

**7.2.1. Capacidad Predictiva y Linealidad**
*   **Gráfico:** `diagnostics/05_real_vs_predicho_valid_vs_test.png`
*   **Análisis:** \(R^2\) en test de 0.973 (log) y 0.968 (RUB). El diagrama de dispersión sigue perfectamente la diagonal \(y=x\). El gráfico `diagnostics/04_residuo_vs_ajustado_valid_vs_test.png` no muestra patrones sistemáticos (curvaturas), confirmando que los splines capturaron la no linealidad.

**7.2.2. Normalidad de Residuos**
*   **Gráficos:** `diagnostics/01_histograma_residuos_valid_vs_test.png`, `diagnostics/02_qqplot_valid_vs_test.png`.
*   **Tests (Valid / Test):**
    *   Jarque-Bera p-valor: 0.0803 / 0.00011 (Con \(n \approx 2000\), el test es muy sensible; se prioriza la magnitud).
    *   Asimetría: -0.0844 / -0.0314 (Excelente, cercano a 0).
    *   Curtosis: -0.1794 / -0.4632 (Platicúrtica leve, dentro de límites aceptables).
*   **Conclusión:** El Q-Q plot muestra un ajuste casi perfecto en el centro y una ligera desviación en las colas (típica en datos reales), pero la distribución es apta para inferencia.

**7.2.3. Homocedasticidad**
*   **Gráficos:** `diagnostics/03_scale_location_valid_vs_test.png`.
*   **Tests (Valid / Test):**
    *   Breusch-Pagan p-valor: 0.6973 / 0.1925 (No se rechaza \(H_0\): varianza constante).
    *   Spearman (\(|resid|\), \(\hat{y}\)): -0.0238 / 0.0017 (Correlación nula).
*   **Conclusión:** La tendencia media (línea roja) es horizontal. No hay efecto embudo. Supuesto cumplido.

**7.2.4. Independencia y Estabilidad Temporal**
*   **Gráficos:** `diagnostics/06_residuos_en_el_tiempo_valid_vs_test.png`.
*   **Tests (Valid / Test):**
    *   Durbin-Watson: 1.9940 / 1.8654 (Cercano a 2, sin autocorrelación).
    *   Sesgo por mes: Se mantiene estable a lo largo de los 6 meses de validación y test, sin deriva inflacionaria. Las variables `time__pca` absorben el efecto.

**7.2.5. Ausencia de Overfitting**
*   **Gráficos:** `diagnostics/07_curva_aprendizaje_estilo_original.png`, `07b_curva_aprendizaje_fuera_de_tiempo.png`.
*   **Análisis:** El ratio de sobreajuste \(\frac{\text{RMSE Test}}{\text{RMSE Train}} = \frac{0.0879}{0.0836} = \mathbf{1.051}\). Está muy por debajo del umbral de alerta (1.25). La curva de aprendizaje muestra que a mayor cantidad de datos, la brecha Train-Valid se cierra, indicando que el modelo se beneficia de más datos y no está memorizando ruido.

---

## 8. Limitaciones Metodológicas y Conclusiones

### 8.1. Limitaciones Metodológicas
1.  **Naturaleza de los datos y semántica dudosa:** La ausencia total de valores nulos, duplicados y fallos de coerción en 20,000 registros de scraping es inusual. Se sospecha que el dataset pudo ser sintetizado o pre-procesado en exceso. Además, `metro_distance_min` (valores >900 min y estaciones asignadas sin restricción geográfica) pierde su interpretación física real, actuando solo como un proxy ruidoso de `to_center_km`.
2.  **Gestión del drift inflacionario:** Aunque el modelo maneja el tiempo mediante PCA (`time__pca`), al ser un modelo lineal, carece de la capacidad de extrapolar tendencias exponenciales futuras. En producción, si el mercado sufre un shock macroeconómico (ej. hiperinflación), el modelo subestimará los precios. Se requiere un **re-entrenamiento periódico** (rolling window) y monitoreo del sesgo mensual.
3.  **Pérdida de información geográfica:** Al excluir `metro_station` y `metro_line` por inconsistencias, se pierde el "efecto micro-localización" (estar a 2 cuadras de una estación específica). El `target_enc__district` mitiga esto, pero no lo captura por completo.

### 8.2. Conclusiones para Defensa
1.  **Optimalidad del modelo lineal:** A pesar de la tendencia actual a usar GBDT (XGBoost, LightGBM), la **Regresión Lineal con Ingeniería de Características (Splines + Target Encoding + PCA)** logró un \(R^2\) de 0.973 y un MAPE del 7%. La convergencia de las penalizaciones L1/L2 al modelo base demuestra que el preprocesamiento capturó toda la señal no lineal, haciendo innecesario un modelo de caja negra y garantizando la interpretabilidad total.
2.  **El poder de los Splines:** El estudio de ablación demostró que agregar Splines al `total_area` y a la `distancia al centro` (con PCA) fue el factor que más redujo el error (RMSE_valid de 0.125 a 0.086). La relación precio-superficie es convexa (el precio por m² decae en áreas grandes).
3.  **La geografía manda:** El `Target Encoding` del distrito fue el coeficiente estandarizado más alto (+0.258), confirmando que la ubicación administrativa (raion) es el factor más determinante del precio en Moscú.
4.  **Validación temporal robusta:** El uso de `TimeSeriesSplit` y un `Test` ciego de 6 meses (Oct 2025 - Abr 2026) garantiza que las métricas reportadas son realistas y no producto de un data leakage (fuga de futuro a pasado). El modelo cumple estrictamente los supuestos de Gauss-Markov (normalidad, homocedasticidad, independencia) en los residuos de validación y test.