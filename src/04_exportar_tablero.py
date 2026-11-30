"""Sprint 3 · Paso 4: exporta los datos que usa el tablero (dashboard/datos_tablero.json).

Entrada: salidas de 01_preparacion.py, pipeline_aire.py, 02_historico.py, 03_modelo.py y 05_senales.py
Salida:  dashboard/datos_tablero.json  (se incrusta en dashboard/index.html)
Uso (desde la raíz del repositorio): python src/04_exportar_tablero.py
"""
from pathlib import Path
import json
import numpy as np, pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
PROC, DASH = RAIZ / 'data' / 'processed', RAIZ / 'dashboard'; DASH.mkdir(exist_ok=True)
ANIOS = list(range(2015, 2025))
def L(s, nd=0):
    """Lista JSON: NaN -> null, redondeo fijo."""
    out = []
    for v in s:
        if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v): out.append(None)
        else: out.append(int(round(float(v))) if nd == 0 else round(float(v), nd))
    return out

d = pd.read_csv(PROC / 'dias_procesados_2015_2024.csv', parse_dates=['fecha'])
cov = pd.read_csv(PROC / 'cobertura_dias_mensual_10a.csv')
mens = pd.read_csv(PROC / 'pm10_mensual_10a.csv')
rep = pd.read_csv(PROC / 'representatividad_anual.csv', index_col=0)
caty = pd.read_csv(PROC / 'categorias_anuales_pm10.csv', index_col=0)
cic = pd.read_csv(PROC / 'ciclo_horario_pm10_10a.csv')
fi = pd.read_csv(PROC / 'fiestas_decembrinas.csv')
cor = pd.read_csv(PROC / 'correlaciones_spearman_10a.csv')
wsb = pd.read_csv(PROC / 'pm10_por_viento.csv')
ch = json.loads((PROC / 'cifras_historico.json').read_text(encoding='utf-8'))
cm = json.loads((PROC / 'cifras_modelo.json').read_text(encoding='utf-8'))
met = pd.read_csv(PROC / 'modelo_metricas.csv')
pb = pd.read_csv(PROC / 'modelo_error_por_banda.csv'); pc = pd.read_csv(PROC / 'modelo_error_por_cambio.csv')
ph = pd.read_csv(PROC / 'modelo_error_por_hora.csv'); pmes = pd.read_csv(PROC / 'modelo_error_por_mes.csv')
al = pd.read_csv(PROC / 'modelo_alertas.csv')
s24 = pd.read_csv(PROC / 'serie_2024_observado_predicho.csv', index_col=0, parse_dates=True)
h = pd.read_csv(PROC / 'tla_horario_2015_2024.csv', parse_dates=['fecha_hora'])

# cobertura por año-mes (matriz 10 x 12) por contaminante
COV = {p: [L([cov[(cov.anio == y) & (cov.mes == m)][p].sum() for m in range(1, 13)]) for y in ANIOS] for p in ['PM10', 'O3', 'PM2.5']}
MEN = {k: [L([mens[(mens.anio == y) & (mens.mes == m)][k].iloc[0] for m in range(1, 13)], 1) for y in ANIOS] for k in ['media', 'anomalia', 'pct_mala_o_peor']}
MEN['valido'] = [[bool(mens[(mens.anio == y) & (mens.mes == m)].valido.iloc[0]) for m in range(1, 13)] for y in ANIOS]
o3m = (d.groupby(['anio', 'mes']).O3_max_h.mean() * 1000).unstack().reindex(index=ANIOS, columns=range(1, 13))
o3ok = (d.groupby(['anio', 'mes']).O3_max_h.count() / d.groupby(['anio', 'mes']).size()).unstack().reindex(index=ANIOS, columns=range(1, 13)) >= .75
MEN['o3'] = [L(o3m.where(o3ok).loc[y].values, 1) for y in ANIOS]

# serie diaria de 10 años
DIA = dict(inicio='2015-01-01', pm10=L(d.PM10_media_d), cat=L(d.PM10_cat_d), o3=L(d.O3_max_h * 1000))

# ciclo horario por temporada (10 años) y por día de la semana
CIC = {t: dict(med=L(cic[cic.temporada == t].mediana, 1), p25=L(cic[cic.temporada == t].p25, 1), p75=L(cic[cic.temporada == t].p75, 1)) for t in ('seca', 'lluvias')}
h['hora'] = h.fecha_hora.dt.hour
h['mes'] = h.fecha_hora.dt.month
# regla del 75 %: sólo horas de meses válidos
okm = {(int(r.anio), int(r.mes)): r.PM10 >= 75 for r in cov.itertuples()}
oko = {(int(r.anio), int(r.mes)): r.O3 >= 75 for r in cov.itertuples()}
h['ok_pm10'] = [okm.get((a, m), False) for a, m in zip(h.anio, h.mes)]; h['ok_o3'] = [oko.get((a, m), False) for a, m in zip(h.anio, h.mes)]
O3H = L(h[h.ok_o3].groupby('hora').O3.mean() * 1000, 1)
CH_MES = h[h.ok_pm10].groupby(['mes', 'hora']).PM10.agg(['median', lambda x: x.quantile(.25), lambda x: x.quantile(.75)])
CLIM_HORA = {str(m): dict(med=L(CH_MES.loc[m]['median'], 1), p25=L(CH_MES.loc[m].iloc[:, 1], 1), p75=L(CH_MES.loc[m].iloc[:, 2], 1)) for m in range(1, 13)}

# 2024 hora por hora: observado y predicciones (alineadas a la hora objetivo)
S = dict(inicio=str(s24.index[0]), obs=L(s24.obs))
for H in (1, 2, 3):
    S[f'p{H}'] = L(s24[f'p{H}']); S[f'lo{H}'] = L(s24[f'lo{H}']); S[f'hi{H}'] = L(s24[f'hi{H}'])

# meteorología de 2024 (viento) para el contexto del simulador
S['ws'] = L(h[h.anio == 2024].WS, 1)

OUT = dict(
    generado='2015-2024 · estación TLA · SEMADET', anios=ANIOS,
    cobertura=COV, mensual=MEN, climatologia=ch['climatologia_pm10'],
    representatividad={str(y): dict(meses=int(rep.loc[y, 'meses_validos']), rep=bool(rep.loc[y, 'representativo']),
                                    anom=None if pd.isna(rep.loc[y, 'anomalia_media']) else float(rep.loc[y, 'anomalia_media']),
                                    dias=int(rep.loc[y, 'dias_validos']), seca=None if pd.isna(rep.loc[y, 'media_seca']) else float(rep.loc[y, 'media_seca']),
                                    lluvias=None if pd.isna(rep.loc[y, 'media_lluvias']) else float(rep.loc[y, 'media_lluvias'])) for y in ANIOS},
    categorias={str(y): dict(p=L([caty.loc[y, str(k)] for k in range(5)], 1), n=int(caty.loc[y, 'n_dias'])) for y in ANIOS},
    tendencia=ch['tendencia'], dia=DIA, ciclo=CIC, o3_hora=O3H, semana=ch['dow'], clim_hora=CLIM_HORA,
    fiestas=json.loads(fi.to_json(orient='records')), correlaciones=json.loads(cor.round(3).to_json(orient='records')),
    viento=json.loads(wsb.round(1).to_json(orient='records')), lluvia=ch['lluvia'], o3_cambio=ch['o3_cambio_2017'],
    modelo=dict(metricas=json.loads(met.round(3).to_json(orient='records')), banda=json.loads(pb.round(2).to_json(orient='records')),
                cambio=json.loads(pc.round(2).to_json(orient='records')), hora=json.loads(ph.round(2).to_json(orient='records')),
                mes=json.loads(pmes.round(3).to_json(orient='records')), alertas=json.loads(al.round(3).to_json(orient='records')),
                cobertura80=cm['cobertura80'], importancia=cm['importancia'], umbral=cm['umbral_alerta'], config=cm['config'],
                n_entrenamiento=cm['n_entrenamiento_final']),
    serie2024=S,
    senales=dict(espectro=json.loads(pd.read_csv(PROC / 'senales_espectro.csv').to_json(orient='records')),
                 **{k: json.loads((PROC / 'cifras_senales.json').read_text(encoding='utf-8'))[k] for k in ('picos', 'amplitud_diaria_mes', 'var_lenta', 'var_diaria', 'remuestreo')}))
txt = json.dumps(OUT, ensure_ascii=False, separators=(',', ':'))
(DASH / 'datos_tablero.json').write_text(txt, encoding='utf-8')
print(f'datos_tablero.json: {len(txt) / 1024:.0f} KB')

# versión que abre sin servidor (doble clic): los datos van dentro del HTML
idx = DASH / 'index.html'
if idx.exists():
    html = idx.read_text(encoding='utf-8')
    marca = '<!--DATOS-->'
    assert marca in html, 'falta la marca <!--DATOS--> en dashboard/index.html'
    off = html.replace(marca, '<script>window.__DATOS__=' + txt.replace('</', '<\\/') + ';</script>')
    (DASH / 'tablero_sin_servidor.html').write_text(off, encoding='utf-8')
    print('tablero_sin_servidor.html generado')
