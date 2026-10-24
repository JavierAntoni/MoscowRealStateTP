# Diagnóstico completo — modelo ganador: **LinearRegression** (56 features)

Split: train n=16012 (80.1 %) / valid n=1995 (10.0 %) / test n=1993 (10.0 %)

Conjunto de ajuste en este entrenamiento: `train`.

## 1. Métricas por partición

| Métrica | train | valid | test |
|---|---:|---:|---:|
| MSE_log | 0.0070 | 0.0073 | 0.0077 |
| RMSE_log | 0.0836 | 0.0856 | 0.0879 |
| MAE_log | 0.0677 | 0.0692 | 0.0720 |
| MedAE_log | 0.0589 | 0.0585 | 0.0638 |
| R2_log | 0.9763 | 0.9749 | 0.9731 |
| R2_ajustado_log | 0.9762 | 0.9741 | 0.9723 |
| Sesgo_log (media real-pred) | 1.16e-15 | 0.0126 | 0.0233 |
| Desv_residuos_log | 0.0836 | 0.0847 | 0.0848 |
| Asimetria_residuos | -0.0236 | -0.0844 | -0.0314 |
| Exceso_curtosis_residuos | -0.2623 | -0.1794 | -0.4632 |
| Max_|z|_residuo | 3.7449 | 3.4363 | 3.0704 |
| MSE_RUB | 24,515,942 | 28,218,277 | 30,602,561 |
| RMSE_RUB | 4,951 | 5,312 | 5,532 |
| MAE_RUB | 3,488 | 3,774 | 3,915 |
| R2_RUB | 0.9722 | 0.9711 | 0.9677 |
| Sesgo_RUB (media real-pred) | -7 | 683 | 1,315 |
| MAPE_% | 6.8185 | 6.8378 | 7.0104 |
| MSPE (≈MAPE², error % al cuadrado) [%²] | 71.7403 | 71.9345 | 72.4258 |
| RMSPE_% (raíz del MSPE) | 8.4700 | 8.4814 | 8.5103 |
| sMAPE_% | 6.7691 | 6.8667 | 7.1204 |
| Aciertos_±10% | 75.5059 | 74.9875 | 74.3101 |
| Aciertos_±20% | 98.3325 | 98.7970 | 99.1470 |
| Spearman(|resid|, ŷ) [heteroced.] | -0.0024 | -0.0238 | 0.0017 |
| Jarque-Bera p-valor | 5.101e-11 | 0.0803 | 0.0001149 |
| Breusch-Pagan p-valor | 0.0742 | 0.6973 | 0.1925 |
| Durbin-Watson (≈2 = sin autocorr.) | 1.9847 | 1.9940 | 1.8654 |
| n | 16,012 | 1,995 | 1,993 |

> **MAPE²:** el cuadrado literal del MAPE no tiene interpretación estándar; se reporta el **MSPE** (media del error porcentual al cuadrado, en %²) y su raíz RMSPE, que son su equivalente correcto.

## 2. Semáforo de calidad (reglas prácticas, NO estándares universales)

| Criterio | valid | test | Regla | Estado |
|---|---:|---:|---|---|
| Sobreajuste: RMSE_log (valid | test) / train | 1.0236 | 1.0510 | ≤1.10 OK, ≤1.25 atención | **OK** |
| Sesgo medio (log) | 0.0126 | 0.0233 | |sesgo| ≤0.02 OK, ≤0.05 atención | **ATENCIÓN** |
| R² (log) | 0.9749 | 0.9731 | ≥0.90 OK, ≥0.80 atención | **OK** |
| MAPE % | 6.8378 | 7.0104 | ≤10 OK, ≤15 atención | **OK** |
| Asimetría de residuos | -0.0844 | -0.0314 | |skew| ≤0.5 OK, ≤1 atención | **OK** |
| Exceso de curtosis | -0.1794 | -0.4632 | |kurt| ≤1 OK, ≤3 atención | **OK** |
| Heterocedasticidad Spearman(|r|,ŷ) | -0.0238 | 0.0017 | |ρ| ≤0.10 OK, ≤0.25 atención | **OK** |
| Autocorrelación (Durbin-Watson) | -0.0060 | -0.1346 | |DW−2| ≤0.5 OK, ≤1 atención | **OK** |

**Cómo leerlo:** con n ≈ 2 000 los tests de Jarque-Bera y Breusch-Pagan rechazan casi siempre (son muy sensibles); guíate por magnitud (skew, curtosis, ρ) y por las gráficas, no solo por el p-valor.

Valid y test deberían dar métricas parecidas entre sí y cercanas a train; una brecha grande entre train y valid/test indica sobreajuste, y un sesgo creciente por mes indica deriva temporal.
