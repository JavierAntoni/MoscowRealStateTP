# Reporte de ablación y diagnóstico (Etapa 03/04)

Ridge sobre `log1p(monthly_rent_rub)`; alpha elegido solo con *valid*. Test no interviene en ninguna decisión.

## 1. Ablación acumulativa

| Variante | α | RMSE valid | RMSE test | Sesgo valid | Sesgo test | MAPE test % | ρ(\|r\|,ŷ) test |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0. Baseline (v1) | 0.0001 | 0.1452 | 0.1521 | +0.068 | +0.083 | 10.86 | +0.07 |
| c. Control: tendencia lineal | 10.0 | 0.1526 | 0.1633 | -0.083 | -0.103 | 15.24 | +0.13 |
| 1. + tiempo (spline, const.) | 10.0 | 0.1280 | 0.1275 | -0.002 | +0.013 | 9.99 | +0.17 |
| 2. + spline total_area | 10.0 | 0.1247 | 0.1242 | +0.002 | +0.017 | 9.61 | +0.16 |
| 3. + metro log/spline (FINAL) | 0.0001 | 0.0856 | 0.0879 | +0.013 | +0.023 | 7.01 | +0.00 |
| c. Control: FINAL + Box-Cox λ=-0.2 | 10.0 | 0.0923 | 0.0936 | +0.013 | +0.024 | 7.41 | -0.00 |

λ de Box-Cox por máxima verosimilitud (solo train): **0.072** (≈ log). Un λ más agresivo (−0.2) reduce ρ (ver fila de control) a cambio de algo más de RMSE: es un intercambio de precisión por homocedasticidad, no una mejora neta.

## 2. Sesgo por segmento — test (modelo final vs baseline)

**Distancia al centro (quintiles de train)**

| Segmento | n | RMSE baseline | RMSE final | Desv. resid. baseline | Desv. resid. final |
|---|---:|---:|---:|---:|---:|
| (-inf, 8.06] | 422 | 0.1710 | 0.0910 | 0.1532 | 0.0878 |
| (8.06, 11.63] | 369 | 0.1666 | 0.0876 | 0.1447 | 0.0840 |
| (11.63, 14.72] | 399 | 0.1441 | 0.0841 | 0.1180 | 0.0821 |
| (14.72, 20.52] | 411 | 0.1437 | 0.0834 | 0.1173 | 0.0808 |
| (20.52, inf] | 392 | 0.1309 | 0.0931 | 0.0934 | 0.0886 |

**Cuantil de ŷ (quintiles de train)**

| Segmento | n | RMSE baseline | RMSE final | Desv. resid. baseline | Desv. resid. final |
|---|---:|---:|---:|---:|---:|
| (-inf, 10.3] | 345 | 0.1265 | 0.0896 | 0.0975 | 0.0872 |
| (10.3, 10.597] | 407 | 0.1445 | 0.0887 | 0.1144 | 0.0838 |
| (10.597, 10.837] | 374 | 0.1529 | 0.0849 | 0.1260 | 0.0835 |
| (10.837, 11.135] | 412 | 0.1621 | 0.0864 | 0.1411 | 0.0834 |
| (11.135, inf] | 455 | 0.1717 | 0.0898 | 0.1520 | 0.0855 |

## 3. Sensibilidad «sin propiedades de lujo» (solo diagnóstico)

Se excluye el 5 % con mayor ŷ. **No** se propone como cambio del modelo: filtrar por una función del objetivo introduce sesgo de selección y no resuelve la causa.

| Partición | Modelo | RMSE (todas) | RMSE (sin top 5 %) | ρ (todas) | ρ (sin top 5 %) |
|---|---|---:|---:|---:|---:|
| valid | baseline | 0.1452 | 0.1430 | +0.15 | +0.13 |
| valid | final | 0.0856 | 0.0859 | -0.02 | -0.02 |
| test | baseline | 0.1521 | 0.1510 | +0.07 | +0.07 |
| test | final | 0.0879 | 0.0882 | +0.00 | +0.01 |

![antes/después](figures/07_before_after.png)