# Calidad del aire en Tlaquepaque · 10 años y pronóstico a 3 horas

Análisis histórico 2015-2024 y modelo predictivo de PM₁₀ para la estación **TLA (Tlaquepaque)**, Jalisco, con el Índice AIRE Y SALUD (NOM-172-SEMARNAT-2023).
**Sprint 3 · cierre del proyecto.**

**Equipo 4 · Pollos Asados El ING**
Integrantes: Eduardo Yoab Venegas García (líder), Jonathan Emmanuel Alcantar López y Ana Yoseline Acosta Arreola.
Análisis y Visualización de la Información · 26B · CUCEI, Universidad de Guadalajara.

- Sprint 1 (marzo de 2024): https://github.com/Yapower/calidad-aire-tlaquepaque-marzo-2024
- Sprint 2 (2024 vs. 2023): https://github.com/JonaHyperFC/Analisis-Calidad-Aire-Anual-2023-2024-Tlaquepaque

**Tablero final y presentación:** https://claude.ai/artifact/B1DGeB3vbE7hGXrPbGiXWH (también en `dashboard/index.html`; `dashboard/tablero_sin_servidor.html` abre con doble clic).
**Reporte final (PDF):** `reports/26B_AVI_d04_sp3_eq4_Venegas_Garcia_Eduardo_Yoab.pdf`

## Estructura

```
data/raw/        Bases originales de SEMADET, una por año (BD_2015.xlsx ... BD_2024.xlsx). No se modifican.
data/processed/  Resultados del procesamiento (CSV y JSON).
src/             Código, en el orden en que se ejecuta.
figures/         Gráficas del análisis histórico (H1-H9), del análisis de señal (S1-S4) y del modelo (M1-M6).
models/          Modelos entrenados (+1, +2 y +3 h).
dashboard/       Tablero final y presentación (index.html) con sus datos (datos_tablero.json).
reports/         Reporte final en PDF.
docs/            Decisiones metodológicas.
```

## Cómo reproducir

1. Instalar Python 3.10 o superior y las bibliotecas: `pip install -r requirements.txt`
2. Colocar los 10 archivos anuales en `data/raw/` (ver `data/raw/LEEME.md`).
3. Desde la raíz del repositorio, ejecutar en orden:

```
python src/01_preparacion.py         # extrae TLA 2015-2024, cobertura y marcas de atípicos      (~2 min)
python src/pipeline_aire.py          # indicadores y categorías NOM-172 (el mismo del Sprint 2)
python src/02_historico.py           # análisis de 10 años: tablas y figuras H1-H9
python src/03_modelo.py              # modelo de PM10 a +1, +2 y +3 h: métricas y figuras M1-M6  (~3 min)
python src/05_senales.py             # remuestreo, espectro, espectrograma y filtros: figuras S1-S4
python src/04_exportar_tablero.py    # datos del tablero (dashboard/datos_tablero.json)
```

Sin los archivos originales se puede empezar en `pipeline_aire.py`, porque `data/processed/tla_horario_2015_2024.csv` ya está incluido.
El PDF del reporte se genera desde `reports/reporte_sprint3.html` con `python reports/generar_pdf.py`, que también numera los índices (requiere `pip install playwright pypdf` y `playwright install chromium`).
Los resultados son reproducibles: la semilla del modelo es fija (`random_state=0`).

## Resultados principales

**Histórico (PM₁₀, 2015-2024)**
- No hay una tendencia de largo plazo demostrable: pendiente de Sen +0.57 µg/m³ por año, Mann-Kendall estacional p = 0.38.
- La estacionalidad domina: diciembre-enero promedian 60-62 µg/m³ y agosto-septiembre 29 µg/m³.
- 2023 fue el año más alto (+12.4 µg/m³ sobre lo normal del mes) y 2024 volvió por debajo (−4.6).
- Las madrugadas de Navidad y Año Nuevo tienen los picos horarios más altos de la década (hasta 594 µg/m³ el 25 de diciembre de 2018).
- Análisis de señal: los ciclos dominantes son el anual (8.7 % de la varianza horaria) y el de 12 h (4.2 %, por los dos picos diarios de las 8 h y 21 h). El ciclo diario filtrado tiene amplitud de ±38 µg/m³ en diciembre y ±11 en septiembre.

**Modelo (prueba en 2024, gradient boosting)**

| Horizonte | MAE (µg/m³) | RMSE (µg/m³) | R² | Mejora del RMSE vs. persistencia |
|---|---|---|---|---|
| +1 hora | 10.5 | 14.3 | 0.74 | 11 % |
| +2 horas | 13.9 | 18.7 | 0.56 | 20 % |
| +3 horas | 15.0 | 20.2 | 0.49 | 27 % |

## Archivos de salida principales (data/processed/)

| Archivo | Contenido |
|---|---|
| `tla_horario_2015_2024.csv` | Serie horaria de TLA (87,672 horas), sin modificar datos |
| `dias_procesados_2015_2024.csv` | Indicador, categoría y contaminante dominante por día (3,653 días) |
| `cobertura_dias_mensual_10a.csv` | % de días con indicador válido por mes, año y contaminante |
| `pm10_mensual_10a.csv` | Media mensual, validez, anomalía y % de días Mala o peor |
| `representatividad_anual.csv` | Meses válidos por año y si el año es representativo |
| `tendencia_kendall_estacional.csv` | Prueba de tendencia y pendiente de Sen |
| `validez_meteorologia.csv` | Cobertura y exclusiones de humedad y lluvia |
| `correlaciones_spearman_10a.csv` | PM₁₀ y O₃ contra viento, humedad, lluvia, temperatura, NO₂ y CO |
| `fiestas_decembrinas.csv` | Pico de madrugada en Navidad y Año Nuevo contra las demás noches |
| `senales_*.csv`, `cifras_senales.json` | Series remuestreadas, periodograma, picos, espectrograma y resultados de los filtros |
| `modelo_metricas.csv` | MAE, RMSE y R² por horizonte y modelo (validación 2023 y prueba 2024) |
| `predicciones_2024.csv` | Cada predicción de 2024 con su observado, error e intervalo |
| `modelo_error_por_*.csv` | Error por nivel de concentración, tamaño del cambio, hora y mes |
| `modelo_alertas.csv` | Aciertos y falsas alarmas del umbral de 60 µg/m³ |

## Criterios principales

- No se rellenan ni interpolan datos faltantes; los atípicos se marcan, no se eliminan.
- Un día vale con al menos 18 horas (NOM-172-SEMARNAT-2023, numeral 5.2.5.4) y un mes, si al menos 75 % de sus días vale; todo resumen mensual, anual u horario usa sólo meses válidos.
- La tendencia se mide sobre anomalías mensuales para no confundir huecos de una temporada con cambios reales.
- El modelo sólo usa información disponible en la hora de origen y se evalúa en un año que nunca vio (2024).
- Detalle en `docs/decisiones_metodologicas.md`.

## Fuente de los datos

Datos históricos de la red de monitoreo de Jalisco (SEMADET): https://aire.jalisco.gob.mx/Dhistoricos
Norma: NOM-172-SEMARNAT-2023.
