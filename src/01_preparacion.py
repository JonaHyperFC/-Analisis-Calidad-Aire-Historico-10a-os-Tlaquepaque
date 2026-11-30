"""Sprint 3 · Paso 1: extracción de TLA 2015-2024, cobertura y revisión de atípicos.

Mismas reglas que el Sprint 2 (src/01_preparacion.py), ampliadas a 10 años:
  - se filtra la estación TLA de cada BD_<año>.xlsx (hoja 'Data');
  - se arma la malla horaria completa de cada año (las horas sin registro quedan vacías);
  - no se rellena, no se interpola y no se borra ningún dato;
  - los atípicos se MARCAN en atipicos_marcados.csv, no se eliminan.

Entrada: data/raw/BD_2015.xlsx ... BD_2024.xlsx
Salida:  data/processed/tla_horario_2015_2024.csv, cobertura_mensual.csv,
         cobertura_anual.csv, atipicos_marcados.csv, texto_no_numerico.csv
Uso (desde la raíz del repositorio): python src/01_preparacion.py
"""
import pandas as pd, numpy as np
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
UP = RAIZ / 'data' / 'raw'; OUT = RAIZ / 'data' / 'processed'
OUT.mkdir(parents=True, exist_ok=True)
ANIOS = range(2015, 2025)
VARS = ['O3', 'NO', 'NO2', 'NOX', 'SO2', 'CO', 'PM10', 'PM2.5', 'IT', 'ET', 'RH', 'WS', 'WD', 'PP', 'ATM', 'RS', 'UVI']

# ---------- PASO 1: extraer TLA y unificar ----------
frames, textos = [], []
for y in ANIOS:
    raw = pd.read_excel(UP / f'BD_{y}.xlsx', sheet_name='Data')
    raw.columns = [str(c).strip().upper() for c in raw.columns]          # 'dia ' -> 'DIA'
    t = raw[raw.STATION.astype(str).str.strip() == 'TLA'].copy()
    t['fecha_hora'] = pd.to_datetime(t['DATE'])
    for c in VARS:
        if c not in t: t[c] = np.nan
        # textos (banderas u otros) que no son número: se registran y quedan vacíos
        s = t[c]; num = pd.to_numeric(s, errors='coerce')
        txt = s[s.notna() & num.isna()]
        if len(txt): textos += [dict(anio=y, variable=c, valor=str(v), n=n) for v, n in txt.astype(str).value_counts().items()]
        t[c] = num
    dup = t.fecha_hora.duplicated().sum()
    assert dup == 0, f'{y}: hay {dup} horas duplicadas'
    malla = pd.date_range(f'{y}-01-01', f'{y}-12-31 23:00', freq='h', name='fecha_hora')
    fuera = (~t.fecha_hora.isin(malla)).sum()
    t = t.set_index('fecha_hora')[VARS].reindex(malla).reset_index()
    t['anio'] = y; frames.append(t)
    print(f'{y}: horas en malla {len(malla):,} | filas TLA en archivo {len(raw[raw.STATION.astype(str).str.strip()=="TLA"]):,} | fuera de malla {fuera}')
d = pd.concat(frames, ignore_index=True)
d['mes'] = d.fecha_hora.dt.month
d.to_csv(OUT / 'tla_horario_2015_2024.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(textos).to_csv(OUT / 'texto_no_numerico.csv', index=False, encoding='utf-8-sig')

# ---------- PASO 2: cobertura por mes, año y variable ----------
n_mes = d.groupby(['anio', 'mes']).size()
cov = (d.groupby(['anio', 'mes'])[VARS].count().div(n_mes, axis=0) * 100).round(1)
cov.to_csv(OUT / 'cobertura_mensual.csv', encoding='utf-8-sig')
cova = (d.groupby('anio')[VARS].count().div(d.groupby('anio').size(), axis=0) * 100).round(1)
cova.to_csv(OUT / 'cobertura_anual.csv', encoding='utf-8-sig')
print('\nCobertura anual (% de horas con dato):'); print(cova.astype(int).to_string())

# ---------- PASO 3: revisión de atípicos (se marca, NO se elimina) ----------
flags = []
def add(df, tipo, var, desc):
    for _, r in df.iterrows():
        flags.append(dict(fecha_hora=r.fecha_hora, variable=var, valor=r[var], tipo=tipo, detalle=desc))
for var in ['PM10', 'PM2.5', 'O3', 'WS']:
    s = d[var]
    # a) pico aislado: >4x la mediana de las 6 horas vecinas (3 antes, 3 después) y > percentil 99
    vec = pd.concat([s.shift(k) for k in (-3, -2, -1, 1, 2, 3)], axis=1).median(axis=1)
    p99 = s.quantile(.99)
    m = (s > 4 * vec) & (s > p99) & vec.notna()
    add(d[m], 'pico_aislado', var, '>4x mediana de vecinas y >P99')
    # b) valores repetidos: >=8 horas consecutivas idénticas (posible sensor atorado)
    run = (s != s.shift()).cumsum(); n = s.groupby(run).transform('size')
    m = (n >= 8) & s.notna() & (s > 0)
    if m.any():
        for _, gg in d[m].groupby(run[m]):
            flags.append(dict(fecha_hora=gg.fecha_hora.iloc[0], variable=var, valor=gg[var].iloc[0], tipo='racha_constante', detalle=f'{len(gg)} horas iguales'))
# c) inconsistencia física: PM2.5 > PM10
m = (d['PM2.5'] > d['PM10'])
add(d[m], 'PM2.5>PM10', 'PM2.5', 'PM2.5 mayor que PM10 en la misma hora')
# d) fuera de rango físico
for var, lo, hi in [('RH', 0, 100), ('WD', 0, 360), ('O3', 0, 0.6), ('PM10', 0, 1000), ('PM2.5', 0, 1000), ('WS', 0, 40), ('ET', -10, 50)]:
    m = (d[var] < lo) | (d[var] > hi); add(d[m], 'fuera_de_rango', var, f'fuera de [{lo},{hi}]')
F = pd.DataFrame(flags); F['anio'] = pd.to_datetime(F.fecha_hora).dt.year
F.to_csv(OUT / 'atipicos_marcados.csv', index=False, encoding='utf-8-sig')
print('\nMarcas por tipo/variable/año:'); print(F.groupby(['tipo', 'variable', 'anio']).size().unstack(fill_value=0).to_string())
