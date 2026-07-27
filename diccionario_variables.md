# Diccionario de Variables — Dataset ENDI 2022-2023 (UNIDO)

Dataset de la Encuesta Nacional de Desnutrición Infantil (ENDI), Ecuador, correspondiente a los años 2022 y 2023.

- **Registros:** 27,511
- **Columnas:** 21
- **Unidad de observación:** niño/a menor de 5 años

## Variables

| Variable | Tipo | Descripción | Valores / Unidad | Rango |
|---|---|---|---|---|
| `id_per` | Numérico (entero) | Identificador único de la persona (niño/a) | ID | — |
| `id_hogar` | Numérico (entero) | Identificador único del hogar | ID | — |
| `edad_meses` | Numérico (entero) | Edad del niño/a en meses | meses | 23 – 59 |
| `edaddias` | Numérico (decimal) | Edad del niño/a en días | días | 730 – 1825 |
| `peso_kg` | Numérico (decimal) | Peso corporal | kg | 7.45 – 29.9 |
| `talla_cm` | Numérico (decimal) | Talla/estatura | cm | 68.4 – 119.9 |
| `imc` | Numérico (decimal) | Índice de masa corporal | kg/m² | 8.71 – 25.28 |
| `sexo` | Categórica | Sexo del niño/a | `F`, `M` | — |
| `area` | Categórica | Área de residencia | `Urbano`, `Rural` | — |
| `region` | Categórica | Región geográfica del Ecuador | `Sierra`, `Costa`, `Amazonia` | — |
| `estrato` | Numérico (entero) | Código de estrato muestral | código | 111 – 2913 |
| `control_prenatal` | Categórica (binaria) | Indica si la madre tuvo control prenatal | `Si`, `No` | — |
| `nro_controles` | Numérico (entero) | Número de controles prenatales realizados | conteo | 0 – 50 |
| `desnutricion_TE` | Categórica (binaria) | Desnutrición crónica (Talla/Edad) | `0` = No, `1` = Sí | — |
| `desnutricion_PE` | Categórica (binaria) | Desnutrición global (Peso/Edad) | `0` = No, `1` = Sí | — |
| `desnutricion_PT` | Categórica (binaria) | Desnutrición aguda (Peso/Talla) | `0` = No, `1` = Sí | — |
| `desnutricion_IMC` | Categórica (binaria) | Desnutrición según IMC | `0` = No, `1` = Sí | — |
| `WAZ` | Numérico (decimal) | Z-score Peso/Edad (OMS) | z-score | -4.39 – 5.05 |
| `HAZ` | Numérico (decimal) | Z-score Talla/Edad (OMS) | z-score | -5.88 – 5.50 |
| `WHZ` | Numérico (decimal) | Z-score Peso/Talla (OMS) | z-score | -4.46 – 5.99 |
| `anio_encuesta` | Numérico (entero) | Año de aplicación de la encuesta | `2022`, `2023` | — |

## Notas

- Las variables `desnutricion_TE`, `desnutricion_PE`, `desnutricion_PT` y `desnutricion_IMC` son binarias y se derivan de los z-scores (`HAZ`, `WAZ`, `WHZ`) según los puntos de corte estándar de la OMS (típicamente < -2 desviaciones estándar indica desnutrición).
- No se detectaron valores nulos en ninguna columna.
