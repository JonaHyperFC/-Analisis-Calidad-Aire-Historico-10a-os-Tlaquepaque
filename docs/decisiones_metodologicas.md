# Decisiones metodológicas · Sprint 3

Registro de las decisiones del Sprint 3. Las reglas 1 a 9 vienen de los Sprints 1 y 2 y no cambian; las demás son nuevas.

## Heredadas de los Sprints 1 y 2

1. **Estación:** TLA (Tlaquepaque). Se filtra de cada archivo anual, que trae todas las estaciones.
2. **Datos faltantes:** no se rellenan, no se interpolan y no se modifican. Una hora sin dato queda vacía.
3. **Atípicos:** se marcan en `data/processed/atipicos_marcados.csv` (1,887 marcas en 10 años), no se eliminan.
4. **Bandas de la NOM-172-SEMARNAT-2023:** las mismas del Sprint 1 (etapa 2024) para los 10 años. Antes de julio de 2024 es una aplicación retrospectiva.
5. **Indicadores:** se reutiliza sin cambios `pipeline_aire.py` del Sprint 2: promedio de 24 h de PM con un mínimo de 18 horas válidas (NOM-172-SEMARNAT-2023, numeral 5.2.5.4); O3 diario = máximo horario (la norma comunica el índice de O3 con el promedio de 1 h). El índice horario de partículas (promedio ponderado de 12 h) exige 2 de las 3 horas más recientes (numeral 5.2.5.3). La categoría diaria es un resumen del día, no el índice horario oficial.
6. **Días sin información:** se conservan como "Sin información" y no cuentan en los porcentajes.
7. **Mes válido:** un mes es válido para un contaminante si al menos 75 % de sus días tiene indicador diario válido. Los meses que no cumplen se muestran en gris y no entran en ningún resumen mensual, anual u horario (promedios, anomalías, tendencia, distribución anual de categorías, ciclos horario y semanal, correlaciones, referencia de las fiestas y referencias del tablero).
8. **Meteorología:** la correlación de Spearman es descriptiva; no demuestra causalidad.
9. **Comprobación:** los resultados de 2023 y 2024 reproducen exactamente los del Sprint 2 (0 diferencias en 731 días).

## Nuevas en el Sprint 3

10. **Periodo:** 2015-2024, 87,672 horas y 3,653 días. Todos los archivos traen exactamente una fila por hora para TLA, sin duplicados.
11. **Contaminante principal:** PM10. Es el único con meses válidos en 9 de los 10 años (75 de 120 meses). PM2.5 sólo tiene 28 meses válidos y no existe de 2015 a 2016 ni en 2018-2019. O3 tiene 99 meses válidos, pero cambia de nivel de golpe (regla 15).
12. **Año representativo:** al menos 8 meses válidos de PM10, con al menos 3 de temporada seca (nov-may) y 3 de lluvias (jun-oct). Cumplen 2015, 2017, 2018, 2023 y 2024. Los demás años se muestran como parciales: un año con sólo meses secos parece peor de lo que fue.
13. **Tendencia:** prueba estacional de Mann-Kendall y pendiente de Sen sobre las anomalías mensuales (media del mes menos el promedio de ese mes calendario en los 10 años). Comparar cada mes contra sí mismo evita el sesgo de los años con huecos en una sola temporada.
14. **2020 sin PM10:** el archivo no trae ningún dato de PM10 de TLA en 2020. No se puede evaluar el efecto del confinamiento por COVID-19 en partículas.
15. **O3:** el 19 de mayo de 2017 el nivel cambia de golpe (promedio del máximo diario de 40 a 67 ppb) y se mantiene. Es compatible con un cambio o recalibración del equipo. No se calcula una tendencia de O3 de 10 años; sólo se informa la de 2018-2024.
16. **Humedad relativa:** se excluye todo mes cuyo rango horario P5-P95 sea menor de 25 puntos. En los meses normales ese rango va de 34 a 68 puntos. Quedan fuera agosto-diciembre de 2023 y los meses de 2024 con dato: el sensor marca casi siempre 36-40 %.
17. **Lluvia:** se excluyen 2017 (0 mm en todo el año) y 2023 (36 mm). En 2015 y 2016 no hay dato.
18. **Fiestas decembrinas:** se compara el máximo horario de la madrugada (0-6 h, con al menos 5 de 7 horas) del 25 de diciembre y del 1 de enero contra la mediana de las demás madrugadas de diciembre y enero del mismo invierno que pertenecen a meses válidos.

## Análisis de señal (apoyo: Core Signal Processing Techniques in MATLAB)

Las técnicas de la ruta de MATLAB Academy se implementaron en Python con SciPy (`src/05_senales.py`) respetando las reglas anteriores.

- **Remuestreo:** diario con al menos 18 h, semanal con al menos 5 días válidos y mensual con al menos 75 % de días válidos. Un periodo que no cumple queda vacío; no se interpola.
- **Espectro:** periodograma de Lomb-Scargle, que acepta muestreo irregular, en lugar de FFT, que exigiría rellenar huecos. Se calcula sobre la serie horaria centrada, para periodos de 4 h a 400 días. Se valida con una señal sintética de ciclos conocidos con los mismos huecos.
- **Tiempo-frecuencia:** periodogramas en ventanas de 30 días desplazadas cada 15 días. Una ventana se calcula sólo si tiene al menos 75 % de horas válidas (148 de 242).
- **Filtros:** Butterworth pasa-bajas (orden 4, > 48 h) y pasa-banda (orden 3, 10-30 h), aplicados con `filtfilt` (fase cero) sólo en tramos continuos de al menos 30 días (720 h), para no filtrar a través de huecos.
- **Uso:** los resultados son descriptivos y justifican las variables del modelo (hora del día, rezagos de hasta 24 h, mes, día de la semana); no modifican los datos de entrada del modelo.

## Modelo predictivo

19. **Objetivo:** PM10 horario a +1, +2 y +3 horas. Estrategia directa: un modelo por horizonte.
20. **Información permitida:** sólo lo disponible en la hora de origen t: PM10 de las últimas 24 h y de hace una semana, medias móviles, cambios recientes, viento, lluvia (con la regla 17), O3 y el calendario de la hora objetivo. No se usan humedad (regla 16), temperatura (sin datos en 2021 y 2024), dirección del viento (sin datos en 2024) ni PM2.5.
21. **Partición temporal:** entrenamiento 2015-2022, validación 2023 (elegir hiperparámetros) y prueba 2024. El modelo final se reentrena con 2015-2023 y se evalúa una sola vez en 2024. No se mezclan horas de distintos años.
22. **Modelo principal:** `HistGradientBoostingRegressor` de scikit-learn. Acepta entradas vacías sin rellenarlas, lo que respeta la regla 2.
23. **Comparación:** persistencia (repetir el valor de la hora t) y regresión Ridge. Ridge necesita entradas completas: dentro del modelo se usa la mediana del entrenamiento y un indicador de dato faltante. La serie original no se toca.
24. **Evaluación:** MAE, RMSE y R² sobre las horas de 2024 en que existen el observado de la hora objetivo y el de la hora de origen. Es el mismo conjunto para los tres modelos.
25. **Intervalo de predicción:** cuantiles 10 y 90 de los residuos de validación (2023) en escala logarítmica. En 2024 cubrió 67-72 % de las horas, menos que el 80 % nominal: se reporta como limitación.
26. **Umbral operativo de alerta:** 60 µg/m³ en la hora (límite superior de "Aceptable"). Es un criterio del equipo para el tablero, no una categoría oficial horaria.
