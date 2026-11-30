"""Sprint 3 · Paso 2: análisis histórico de 10 años (2015-2024) de la estación TLA.

Entrada: data/processed/tla_horario_2015_2024.csv y dias_procesados_2015_2024.csv
Salida:  figures/H1...H9 (*.png) y tablas en data/processed/
Uso (desde la raíz del repositorio): python src/02_historico.py

Reglas heredadas del Sprint 2:
  - un mes es válido para un contaminante si >= 75 % de sus días tiene indicador diario válido;
  - los meses que no cumplen se muestran en gris, no se ocultan ni se rellenan;
  - las correlaciones con meteorología son descriptivas (Spearman), no causales.
Reglas nuevas del Sprint 3 (ver docs/decisiones_metodologicas.md):
  - año representativo: >= 8 meses válidos de PM10, con >= 3 de temporada seca y >= 3 de lluvias;
  - tendencia: prueba estacional de Mann-Kendall y pendiente de Sen sobre anomalías mensuales;
  - humedad relativa: se excluye todo mes cuyo rango P5-P95 horario sea < 25 puntos (sensor atorado);
  - lluvia: se excluyen 2017 (acumulado 0 mm) y 2023 (36 mm), acumulados no plausibles.
"""
from pathlib import Path
import json
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D

RAIZ = Path(__file__).resolve().parents[1]
PROC, FIG = RAIZ / 'data' / 'processed', RAIZ / 'figures'; FIG.mkdir(exist_ok=True)
CATS = ["Buena", "Aceptable", "Mala", "Muy mala", "Extremadamente mala"]
COL = ["#54aa66", "#f1c74b", "#ef9448", "#d65d57", "#9170aa"]; GRIS = "#d3d7db"
INK, MUTED, ACC = '#1f3d33', '#66716a', '#d9822b'
MES = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
ANIOS = list(range(2015, 2025))
SECA, LLUVIAS = [11, 12, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10]
UMBRAL = 75
TH_PM10 = [45, 60, 132, 213]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'axes.titlesize': 10, 'axes.titlelocation': 'left'})
def guardar(fig, nombre): fig.savefig(FIG / nombre, dpi=170, bbox_inches='tight'); plt.close(fig)

# ======================= datos =======================
h = pd.read_csv(PROC / 'tla_horario_2015_2024.csv', parse_dates=['fecha_hora'])
d = pd.read_csv(PROC / 'dias_procesados_2015_2024.csv', parse_dates=['fecha'])
h['hora'] = h.fecha_hora.dt.hour; h['dow'] = h.fecha_hora.dt.dayofweek; h['fecha'] = h.fecha_hora.dt.normalize()

# --- validez de la meteorología (se marca, no se borra: se usa una columna *_ok) ---
q_rh = h.groupby(['anio', 'mes']).RH.quantile([.05, .95]).unstack()
rh_rng = q_rh[.95] - q_rh[.05]                       # en meses normales el rango es de 34 a 68 puntos
rh_bad = rh_rng[rh_rng < 25].index.tolist()
h['RH_ok'] = h.RH.where(~h.set_index(['anio', 'mes']).index.isin(rh_bad))
pp_anual = h.groupby('anio').PP.sum(min_count=1)
PP_EXCL = [2017, 2023]
h['PP_ok'] = h.PP.where(~h.anio.isin(PP_EXCL))
val_met = pd.DataFrame({
    'cobertura_WS': h.groupby('anio').WS.count() / h.groupby('anio').size() * 100,
    'cobertura_RH': h.groupby('anio').RH.count() / h.groupby('anio').size() * 100,
    'cobertura_RH_valida': h.groupby('anio').RH_ok.count() / h.groupby('anio').size() * 100,
    'cobertura_ET': h.groupby('anio').ET.count() / h.groupby('anio').size() * 100,
    'cobertura_PP': h.groupby('anio').PP.count() / h.groupby('anio').size() * 100,
    'PP_acumulada_mm': pp_anual, 'PP_excluida': [y in PP_EXCL for y in ANIOS],
    'cobertura_WD': h.groupby('anio').WD.count() / h.groupby('anio').size() * 100}).round(1)
val_met.to_csv(PROC / 'validez_meteorologia.csv', encoding='utf-8-sig')

# --- indicadores diarios de meteorología con la misma regla de 18 h ---
g = h.groupby('fecha')
met = pd.DataFrame({'WS': g.WS.mean().where(g.WS.count() >= 18), 'RH': g.RH_ok.mean().where(g.RH_ok.count() >= 18),
                    'ET': g.ET.mean().where(g.ET.count() >= 18), 'PP': g.PP_ok.sum(min_count=18),
                    'CO': g.CO.mean().where(g.CO.count() >= 18), 'NO2': g.NO2.mean().where(g.NO2.count() >= 18) * 1000})
d = d.merge(met, left_on='fecha', right_index=True, how='left')
d['O3_ppb'] = d.O3_max_h * 1000
d['pm10_ok'] = d.PM10_media_d.notna(); d['o3_ok'] = d.O3_max_h.notna(); d['pm25_ok'] = d['PM2.5_media_d'].notna()

# ======================= cobertura mensual (días) =======================
gm = d.groupby(['anio', 'mes'])
COV = pd.DataFrame({'PM10': gm.pm10_ok.mean() * 100, 'O3': gm.o3_ok.mean() * 100, 'PM2.5': gm.pm25_ok.mean() * 100}).round(1)
COV.to_csv(PROC / 'cobertura_dias_mensual_10a.csv', encoding='utf-8-sig')
OK = {p: COV[p].unstack().reindex(index=ANIOS, columns=range(1, 13)) >= UMBRAL for p in ['PM10', 'O3', 'PM2.5']}
# columna auxiliar: ¿el día/la hora pertenece a un mes válido? (se usa en TODO resumen mensual, anual u horario)
mes_valido = lambda df, p: [bool(OK[p].loc[a, m]) for a, m in zip(df.anio, df.mes)]
d['mes_valido_pm10'] = mes_valido(d, 'PM10'); d['mes_valido_o3'] = mes_valido(d, 'O3')
h['mes_valido_pm10'] = mes_valido(h, 'PM10'); h['mes_valido_o3'] = mes_valido(h, 'O3')

# ======================= PM10 mensual, climatología y anomalías =======================
pm = gm.PM10_media_d.mean().unstack().reindex(index=ANIOS, columns=range(1, 13))
pmv = pm.where(OK['PM10'])
clim = pmv.mean()                      # climatología: promedio de los meses válidos de cada mes calendario
clim_n = pmv.count()
anom = pmv - clim
mens = []
for y in ANIOS:
    for m in range(1, 13):
        mens.append(dict(anio=y, mes=m, cobertura_dias=COV.PM10.get((y, m), 0.0), valido=bool(OK['PM10'].loc[y, m]),
                         media=pm.loc[y, m], anomalia=anom.loc[y, m], climatologia=clim[m],
                         pct_mala_o_peor=(d[(d.anio == y) & (d.mes == m) & d.pm10_ok].PM10_cat_d >= 2).mean() * 100 if OK['PM10'].loc[y, m] else np.nan))
MENS = pd.DataFrame(mens); MENS.round(2).to_csv(PROC / 'pm10_mensual_10a.csv', index=False, encoding='utf-8-sig')

# --- representatividad anual ---
nval = OK['PM10'].sum(axis=1); nseca = OK['PM10'][SECA].sum(axis=1); nll = OK['PM10'][LLUVIAS].sum(axis=1)
REP = pd.DataFrame({'meses_validos': nval, 'meses_secos': nseca, 'meses_lluvia': nll})
REP['representativo'] = (REP.meses_validos >= 8) & (REP.meses_secos >= 3) & (REP.meses_lluvia >= 3)
REP['anomalia_media'] = anom.mean(axis=1).round(1)
REP['dias_validos'] = d.groupby('anio').pm10_ok.sum()
REP['media_seca'] = pmv[SECA].mean(axis=1).round(1); REP['media_lluvias'] = pmv[LLUVIAS].mean(axis=1).round(1)

# --- tendencia: Mann-Kendall estacional + pendiente de Sen (Hirsch et al., 1982) ---
def seasonal_kendall(A):
    S = V = 0; sl = []
    for m in A.columns:
        s = A[m].dropna(); x = s.index.values.astype(float); yv = s.values; n = len(s)
        for i in range(n):
            for j in range(i + 1, n):
                S += np.sign(yv[j] - yv[i]); sl.append((yv[j] - yv[i]) / (x[j] - x[i]))
        V += n * (n - 1) * (2 * n + 5) / 18
    Z = (S - np.sign(S)) / np.sqrt(V) if V > 0 else np.nan
    return dict(S=S, Z=Z, p=2 * (1 - stats.norm.cdf(abs(Z))), sen=np.median(sl), pares=len(sl))
TK = {'PM10_anomalia_mensual': seasonal_kendall(anom)}
# sensibilidad: sólo años representativos
TK['PM10_solo_anios_representativos'] = seasonal_kendall(anom.loc[REP[REP.representativo].index])
o3m = gm.O3_ppb.mean().unstack().reindex(index=ANIOS, columns=range(1, 13)).where(OK['O3'])
TK['O3_desde_jun2017'] = seasonal_kendall((o3m - o3m.mean()).loc[2018:])
pd.DataFrame(TK).T.round(4).to_csv(PROC / 'tendencia_kendall_estacional.csv', encoding='utf-8-sig')
REP.to_csv(PROC / 'representatividad_anual.csv', encoding='utf-8-sig')
print(REP.to_string()); print(pd.DataFrame(TK).T.round(3).to_string())

# ======================= categorías por año (según PM10) =======================
CATY = d[d.pm10_ok & d.mes_valido_pm10].groupby('anio').PM10_cat_d.value_counts(normalize=True).unstack(fill_value=0).reindex(index=ANIOS, columns=range(5), fill_value=0) * 100
CATY['n_dias'] = d[d.mes_valido_pm10].groupby('anio').pm10_ok.sum().reindex(ANIOS, fill_value=0); CATY['representativo'] = REP.representativo
CATY.round(1).to_csv(PROC / 'categorias_anuales_pm10.csv', encoding='utf-8-sig')

# ======================= eventos atípicos =======================
d['clim_mes'] = d.mes.map(clim)
sd_mes = d[d.pm10_ok].groupby('mes').PM10_media_d.std()
d['z'] = (d.PM10_media_d - d.clim_mes) / d.mes.map(sd_mes)
EV = d[d.pm10_ok].nlargest(15, 'PM10_media_d')[['fecha', 'PM10_media_d', 'z', 'PM10_horas_validas', 'WS']].copy()
md = d.fecha.dt.strftime('%m-%d')
def etiqueta(f):
    s = f.strftime('%m-%d')
    return {'12-24': 'Nochebuena', '12-25': 'Navidad', '01-01': 'Año Nuevo', '12-31': 'Fin de año'}.get(s, '')
EV['fecha_especial'] = EV.fecha.map(etiqueta)
EV.to_csv(PROC / 'eventos_pm10_top15.csv', index=False, encoding='utf-8-sig')
# fiestas decembrinas: máximo horario de la madrugada (0-6 h) del 25 de diciembre y del 1 de enero
# contra la mediana del máximo de madrugada de las demás noches de diciembre y enero del mismo invierno
h['md'] = h.fecha_hora.dt.strftime('%m-%d')
noc = h[h.hora <= 6].groupby('fecha').agg(pm10_max=('PM10', 'max'), n=('PM10', 'count'), mv=('mes_valido_pm10', 'first')).reset_index()
noc = noc[noc.n >= 5]; noc['md'] = noc.fecha.dt.strftime('%m-%d'); noc['mes'] = noc.fecha.dt.month
# la noche festiva es un dato puntual (válida con >= 5 de 7 horas); la referencia "resto" es un resumen,
# por eso sólo usa noches de meses válidos (regla del 75 %)
noc['invierno'] = np.where(noc.mes == 12, noc.fecha.dt.year, noc.fecha.dt.year - 1)
noc = noc[noc.mes.isin([12, 1])]
FI = []
for inv, gg in noc.groupby('invierno'):
    resto = gg[~gg.md.isin(['12-25', '01-01']) & gg.mv].pm10_max
    r = dict(invierno=f'{inv}-{inv + 1}', noches_resto=len(resto), mediana_resto=resto.median(), p75_resto=resto.quantile(.75),
             navidad=gg[gg.md == '12-25'].pm10_max.max() if (gg.md == '12-25').any() else np.nan,
             anio_nuevo=gg[gg.md == '01-01'].pm10_max.max() if (gg.md == '01-01').any() else np.nan)
    if len(resto) >= 20: FI.append(r)
FI = pd.DataFrame(FI); FI.round(1).to_csv(PROC / 'fiestas_decembrinas.csv', index=False, encoding='utf-8-sig'); print(FI.round(0).to_string())
ANO = FI.set_index('invierno').anio_nuevo

# ======================= meteorología y otros contaminantes =======================
pares = [('PM10_media_d', 'WS', 'Viento'), ('PM10_media_d', 'RH', 'Humedad'), ('PM10_media_d', 'PP', 'Lluvia'), ('PM10_media_d', 'ET', 'Temperatura'),
         ('PM10_media_d', 'NO2', 'NO₂ (tráfico)'), ('PM10_media_d', 'CO', 'CO (combustión)'),
         ('O3_ppb', 'ET', 'Temperatura'), ('O3_ppb', 'WS', 'Viento'), ('O3_ppb', 'RH', 'Humedad')]
COR = []
for a, b, lab in pares:
    for temp, ms in [('todo el año', range(1, 13)), ('temporada seca', SECA), ('lluvias', LLUVIAS)]:
        mv = d.mes_valido_pm10 if a.startswith('PM10') else d.mes_valido_o3
        s = d[d.mes.isin(ms) & mv][[a, b, 'anio']].dropna()
        if len(s) >= 30 and s[b].nunique() > 1:
            r, p = stats.spearmanr(s[a], s[b])
            COR.append(dict(contaminante='PM10' if a.startswith('PM10') else 'O3', variable=lab, columna=b, temporada=temp, rho=r, p=p, n=len(s), anios=f'{s.anio.min()}-{s.anio.max()}'))
COR = pd.DataFrame(COR); COR.round(4).to_csv(PROC / 'correlaciones_spearman_10a.csv', index=False, encoding='utf-8-sig')
print(COR[COR.temporada == 'todo el año'].round(2).to_string())
s = d[d.mes_valido_pm10][['PM10_media_d', 'WS']].dropna(); s['bin'] = pd.cut(s.WS, [0, 1.5, 2, 2.5, 3, 3.5, 4, 20], labels=['<1.5', '1.5–2', '2–2.5', '2.5–3', '3–3.5', '3.5–4', '>4'])
WSB = s.groupby('bin', observed=False).PM10_media_d.agg(['median', 'count', lambda x: x.quantile(.25), lambda x: x.quantile(.75)])
WSB.columns = ['mediana', 'n', 'p25', 'p75']; WSB.round(1).to_csv(PROC / 'pm10_por_viento.csv', encoding='utf-8-sig')
s = d[d.mes.isin(LLUVIAS) & d.mes_valido_pm10][['PM10_media_d', 'PP']].dropna()
LL = {'con lluvia (>1 mm)': s[s.PP > 1].PM10_media_d.median(), 'sin lluvia (0 mm)': s[s.PP == 0].PM10_media_d.median(), 'n_con': int((s.PP > 1).sum()), 'n_sin': int((s.PP == 0).sum())}

# ======================= ciclos horario y semanal =======================
h['temporada'] = np.where(h.mes.isin(SECA), 'seca', 'lluvias')
hv = h[h.mes_valido_pm10]                      # sólo horas de meses válidos de PM10
CIC = hv.groupby(['temporada', 'hora']).PM10.agg(['median', lambda x: x.quantile(.25), lambda x: x.quantile(.75)]); CIC.columns = ['mediana', 'p25', 'p75']
CIC.round(1).to_csv(PROC / 'ciclo_horario_pm10_10a.csv', encoding='utf-8-sig')
DOW = hv.groupby('dow').PM10.mean()
O3H = h[h.mes_valido_o3].groupby('hora').O3.mean() * 1000      # sólo meses válidos de O3

# ======================= FIGURAS =======================
# ---------- H1: disponibilidad ----------
fig, axs = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
for ax, p, nombre in zip(axs, ['PM10', 'O3', 'PM2.5'], ['PM₁₀', 'O₃', 'PM₂.₅']):
    z = COV[p].unstack().reindex(index=ANIOS, columns=range(1, 13)).fillna(0).values
    ax.imshow(z, cmap='Blues', vmin=0, vmax=100, aspect='auto')
    for i in range(len(ANIOS)):
        for j in range(12):
            ok = z[i, j] >= UMBRAL
            if ok: ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=INK, lw=1.1))
            ax.text(j, i, f'{z[i, j]:.0f}', ha='center', va='center', fontsize=6.3, color='white' if z[i, j] > 55 else '#555')
    ax.set_xticks(range(12), [m[0] for m in MES]); ax.set_yticks(range(len(ANIOS)), ANIOS)
    ax.set_title(f'{nombre} · meses válidos: {int((z >= UMBRAL).sum())} de 120')
    for s_ in ax.spines.values(): s_.set_visible(False)
fig.suptitle('¿De qué años y meses tenemos datos? % de días con indicador diario válido (recuadro = mes válido, ≥ 75 %)', fontweight='bold', x=.01, ha='left', y=1.03)
fig.tight_layout(); guardar(fig, 'H1_disponibilidad_10a.png')

# ---------- H1b: meteorología ----------
fig, ax = plt.subplots(figsize=(10, 2.8))
filas = [('cobertura_WS', 'Viento (WS)'), ('cobertura_WD', 'Dirección (WD)'), ('cobertura_RH_valida', 'Humedad válida (RH)'), ('cobertura_ET', 'Temperatura (ET)'), ('cobertura_PP', 'Lluvia (PP)')]
z = np.array([[val_met.loc[y, c] for y in ANIOS] for c, _ in filas])
ax.imshow(z, cmap='Blues', vmin=0, vmax=100, aspect='auto')
for i, (c, _) in enumerate(filas):
    for j, y in enumerate(ANIOS):
        excl = (c == 'cobertura_PP' and y in PP_EXCL)
        txt = 'excl.' if excl else f'{z[i, j]:.0f}'
        ax.text(j, i, txt, ha='center', va='center', fontsize=7.5, color='white' if (z[i, j] > 55 and not excl) else '#a2434f' if excl else '#444', fontweight='bold' if excl else 'normal')
        if excl: ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=True, fc='#f6e3e5', ec='white', lw=1))
ax.set_xticks(range(len(ANIOS)), ANIOS); ax.set_yticks(range(len(filas)), [n for _, n in filas])
ax.set_title('Meteorología: % de horas con dato válido por año (excl. = acumulado de lluvia no plausible)')
for s_ in ax.spines.values(): s_.set_visible(False)
guardar(fig, 'H1b_disponibilidad_meteorologia.png')

# ---------- H2: mapa de calor PM10 mes × año ----------
fig, ax = plt.subplots(figsize=(11, 4.6))
z = pmv.values; cm = plt.get_cmap('YlOrRd').copy(); cm.set_bad(GRIS)
ax.imshow(np.ma.masked_invalid(z), cmap=cm, vmin=15, vmax=95, aspect='auto')
for i, y in enumerate(ANIOS):
    for j in range(12):
        v = z[i, j]
        ax.text(j, i, 's/d' if np.isnan(v) else f'{v:.0f}', ha='center', va='center', fontsize=7 if np.isnan(v) else 8.5,
                color='#777' if np.isnan(v) else ('white' if v > 68 else '#222'))
ax.set_xticks(range(12), MES); ax.set_yticks(range(len(ANIOS)), ANIOS)
ax.set_title('PM₁₀ · media mensual de promedios diarios (µg/m³) · gris = mes con < 75 % de días válidos')
for j in range(12): ax.text(j, len(ANIOS) - .35, f'{clim[j + 1]:.0f}', ha='center', va='top', fontsize=8, fontweight='bold', color=INK)
ax.text(-.6, len(ANIOS) - .35, 'Promedio\n10 años', ha='right', va='top', fontsize=7.5, fontweight='bold', color=INK)
ax.set_ylim(len(ANIOS) + .3, -.5)
for s_ in ax.spines.values(): s_.set_visible(False)
guardar(fig, 'H2_mapa_calor_pm10_10a.png')

# ---------- H3: tendencia ----------
fig, ax = plt.subplots(figsize=(12, 4.2))
A = anom.stack().reset_index(); A.columns = ['anio', 'mes', 'anom']; A['t'] = A.anio + (A.mes - .5) / 12
ax.axhline(0, color=MUTED, lw=.8)
for y in ANIOS:
    r = REP.loc[y]
    if r.meses_validos == 0:
        ax.axvspan(y, y + 1, color=GRIS, alpha=.5, lw=0); ax.text(y + .5, 28, 'sin PM₁₀', ha='center', fontsize=7.5, color='#666'); continue
    ax.bar(y + .5, r.anomalia_media, width=.86, color=ACC if r.representativo else '#f2d2b0', alpha=.55, zorder=1)
    ax.text(y + .5, -37, f'{r.anomalia_media:+.1f}', ha='center', fontsize=8, color=INK, fontweight='bold' if r.representativo else 'normal')
    ax.text(y + .5, -40.5, f'{int(r.meses_validos)} meses', ha='center', fontsize=6.5, color='#666')
ax.scatter(A.t, A.anom, s=10, color=INK, alpha=.55, zorder=3, label='Anomalía de cada mes válido')
tk = TK['PM10_anomalia_mensual']; t0 = A.t.mean()
xx = np.array([2015, 2025]); ax.plot(xx, tk['sen'] * (xx - t0), color='#a2434f', lw=1.8, ls='--', zorder=4)
ax.text(2015.1, 37, f"Pendiente de Sen: {tk['sen']:+.2f} µg/m³ por año · Mann-Kendall estacional: p = {tk['p']:.2f} (no significativa)", ha='left', fontsize=8, color='#a2434f')

ax.set_xlim(2015, 2025); ax.set_xticks(np.arange(2015.5, 2025), ANIOS); ax.set_ylabel('Diferencia contra el promedio del mes (µg/m³)')
ax.set_title('¿Hay tendencia de largo plazo? Anomalías mensuales de PM₁₀ (quitando la estacionalidad)')
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=INK, alpha=.6, label='Anomalía de un mes válido'),
                   Patch(color=ACC, alpha=.55, label='Promedio del año (representativo)'), Patch(color='#f2d2b0', alpha=.55, label='Promedio del año (pocos meses)'),
                   Line2D([], [], color='#a2434f', ls='--', label='Tendencia de Sen')], frameon=False, loc='upper center', bbox_to_anchor=(.5, -.08), ncol=4, fontsize=7.5)
ax.set_ylim(-43, 42); ax.axhline(-33.5, color='#ddd', lw=.6)
guardar(fig, 'H3_tendencia_anomalias_pm10.png')

# ---------- H4: estacionalidad (boxplot por mes, 10 años) ----------
fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={'width_ratios': [1.6, 1]})
ax = axs[0]
dv = d[d.pm10_ok & d.apply(lambda r: OK['PM10'].loc[r.anio, r.mes], axis=1)]
data = [dv[dv.mes == m].PM10_media_d.values for m in range(1, 13)]
bp = ax.boxplot(data, positions=range(1, 13), widths=.6, patch_artist=True, showfliers=True,
                flierprops=dict(marker='.', ms=3, alpha=.4, mfc=INK, mec=INK), medianprops=dict(color='#222', lw=1.5))
for m, b in zip(range(1, 13), bp['boxes']): b.set_facecolor(ACC if m in SECA else '#6c8ea4'); b.set_alpha(.75)
for v, t in ((45, 'Buena ≤ 45'), (60, 'Aceptable ≤ 60'), (132, 'Mala ≤ 132')):
    ax.axhline(v, color='#888', ls='--', lw=.8); ax.text(12.55, v, t, fontsize=7, ha='left', va='center', color='#555')
ax.set_xticks(range(1, 13), MES); ax.set_ylabel('PM₁₀, promedio diario (µg/m³)'); ax.set_ylim(0, 240); ax.set_xlim(.4, 13.7)
for m in range(1, 13): ax.text(m, 232, f'n={len(data[m - 1])}', ha='center', fontsize=6.5, color='#777')
ax.set_title('PM₁₀ por mes · días de los meses válidos de 2015 a 2024')
ax.legend(handles=[Patch(color=ACC, alpha=.75, label='Temporada seca (nov–may)'), Patch(color='#6c8ea4', alpha=.75, label='Lluvias (jun–oct)')], frameon=False, loc='upper center', bbox_to_anchor=(.5, .94), ncol=2)
ax = axs[1]
pct = MENS[MENS.valido].groupby('mes').pct_mala_o_peor.mean()
bars = ax.bar(range(1, 13), pct.reindex(range(1, 13)).values, color=[ACC if m in SECA else '#6c8ea4' for m in range(1, 13)], alpha=.85)
for m, v in pct.items(): ax.text(m, v + 1, f'{v:.0f}', ha='center', fontsize=7.5)
ax.set_xticks(range(1, 13), [x[0] for x in MES]); ax.set_ylabel('% de días'); ax.set_ylim(0, max(pct) * 1.18)
ax.set_title('% de días Mala o peor según PM₁₀\n(promedio de los meses válidos)')
fig.tight_layout(); guardar(fig, 'H4_estacionalidad_pm10.png')

# ---------- H5: ciclo horario y semanal ----------
fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.8), gridspec_kw={'width_ratios': [1.3, 1, .8]})
ax = axs[0]
for t, c in (('seca', ACC), ('lluvias', '#6c8ea4')):
    s = CIC.loc[t]; ax.plot(s.index, s.mediana, color=c, lw=2, label=f'Temporada {t}'); ax.fill_between(s.index, s.p25, s.p75, color=c, alpha=.15)
ax.axhline(45, color='#888', ls='--', lw=.8); ax.text(0, 46.5, 'límite Buena (45)', fontsize=7, color='#555')
ax.set_xticks(range(0, 24, 3)); ax.set_xlabel('Hora local del archivo'); ax.set_ylabel('PM₁₀ horario (µg/m³)'); ax.legend(frameon=False)
ax.set_title('PM₁₀ por hora · mediana y P25–P75 (meses válidos)')
ax = axs[1]
ax.plot(O3H.index, O3H.values, color='#2c7893', lw=2); ax.axhline(58, color='#888', ls='--', lw=.8); ax.text(0, 59.5, 'límite Buena (58 ppb)', fontsize=7, color='#555')
ax.set_xticks(range(0, 24, 3)); ax.set_xlabel('Hora local del archivo'); ax.set_ylabel('O₃ horario (ppb)'); ax.set_title('O₃ por hora · promedio (meses válidos)')
ax = axs[2]
nd = ['Lun', 'Mar', 'Mié', 'Jue', 'Vie', 'Sáb', 'Dom']
ax.bar(range(7), DOW.values, color=[INK] * 5 + ['#8cab70'] * 2, alpha=.85)
for i, v in enumerate(DOW.values): ax.text(i, v + .6, f'{v:.0f}', ha='center', fontsize=7.5)
ax.set_xticks(range(7), nd); ax.set_ylim(0, DOW.max() * 1.15); ax.set_ylabel('PM₁₀ horario promedio (µg/m³)')
ax.set_title('PM₁₀ por día de la semana')
fig.tight_layout(); guardar(fig, 'H5_ciclo_horario_semanal.png')

# ---------- H6: categorías por año ----------
fig, ax = plt.subplots(figsize=(12, 4.3))
for i, y in enumerate(ANIOS):
    r = CATY.loc[y]
    if r.n_dias == 0:
        ax.bar(i, 100, color=GRIS, hatch='//', ec='white'); ax.text(i, 50, 'sin\nPM₁₀', ha='center', va='center', fontsize=8, color='#555'); continue
    base = 0
    for k in range(5):
        v = r[k]
        ax.bar(i, v, bottom=base, color=COL[k], ec='white', lw=.6, alpha=1 if r.representativo else .45)
        if v >= 7: ax.text(i, base + v / 2, f'{v:.0f}', ha='center', va='center', fontsize=7.5, fontweight='bold' if r.representativo else 'normal')
        base += v
    ax.text(i, 102, f'{int(r.n_dias)} d', ha='center', fontsize=7, color='#555')
    if not r.representativo: ax.text(i, -9, 'parcial', ha='center', fontsize=7, color='#a2434f')
ax.set_xticks(range(len(ANIOS)), ANIOS); ax.set_ylim(-12, 108); ax.set_ylabel('% de días con PM₁₀ válido')
ax.set_title('Categoría diaria según PM₁₀ por año (sólo días de meses válidos) · tono tenue = año no representativo')
ax.legend(handles=[Patch(color=c, label=n) for c, n in zip(COL[:4], CATS[:4])], frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(.5, -.1))
guardar(fig, 'H6_categorias_por_anio.png')

# ---------- H7: serie de 10 años y eventos ----------
fig, axs = plt.subplots(2, 1, figsize=(13, 6.4), gridspec_kw={'height_ratios': [1.5, 1]})
ax = axs[0]
s = d.set_index('fecha').PM10_media_d
ax.plot(s.index, s.values, color=INK, lw=.5, alpha=.8)
r30 = s.rolling(30, min_periods=20, center=True).mean(); ax.plot(r30.index, r30.values, color=ACC, lw=1.8, label='Media móvil de 30 días')
for y in ANIOS:
    for m in range(1, 13):
        if not OK['PM10'].loc[y, m]: ax.axvspan(pd.Timestamp(y, m, 1), pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(1), color=GRIS, alpha=.45, lw=0)
ax.axhline(60, color='#888', ls='--', lw=.8); ax.axhline(132, color='#d65d57', ls='--', lw=.8)
MESC = {1: 'ene', 2: 'feb', 3: 'mar', 4: 'abr', 5: 'may', 6: 'jun', 7: 'jul', 8: 'ago', 9: 'sep', 10: 'oct', 11: 'nov', 12: 'dic'}
OFF = {'2022-12-10': (-46, 0), '2019-01-01': (34, -6)}
for _, r in EV.head(6).iterrows():
    lab = f"{r.fecha.day} {MESC[r.fecha.month]} {r.fecha.year} · {r.PM10_media_d:.0f}" + (f"\n{r.fecha_especial}" if r.fecha_especial else '')
    off = OFF.get(f'{r.fecha:%Y-%m-%d}', (0, 8))
    ax.annotate(lab, (r.fecha, r.PM10_media_d), xytext=off, textcoords='offset points', ha='center', va='bottom', fontsize=6.8,
                arrowprops=dict(arrowstyle='-', lw=.5, color='#888') if off != (0, 8) else None)
ax.set_ylim(0, 290); ax.set_ylabel('PM₁₀ diario (µg/m³)'); ax.legend(frameon=False, loc='upper right')
ax.set_title('PM₁₀ diario 2015–2024 · gris = mes sin cobertura suficiente · línea gris 60 (Aceptable) · roja 132 (Mala)')
ax = axs[1]
x = np.arange(len(FI))
ax.vlines(x, FI.mediana_resto, FI.p75_resto, color='#9aa39c', lw=6, alpha=.6)
ax.scatter(x, FI.mediana_resto, color=INK, s=28, zorder=3, label='Otras noches de dic-ene (mediana; barra hasta P75)')
ax.scatter(x - .12, FI.navidad, color=ACC, s=42, marker='D', zorder=4, label='Madrugada del 25 de diciembre')
ax.scatter(x + .12, FI.anio_nuevo, color='#a2434f', s=48, marker='*', zorder=4, label='Madrugada del 1 de enero')
for i, r in FI.iterrows():
    for v, dx in ((r.navidad, -.12), (r.anio_nuevo, .12)):
        if pd.notna(v) and v >= 250: ax.text(i + dx, v + 14, f'{v:.0f}', ha='center', fontsize=7)
ax.set_xticks(x, FI.invierno); ax.set_ylabel('PM₁₀ máx. horario 0–6 h (µg/m³)'); ax.set_ylim(0, 660)
ax.legend(frameon=False, fontsize=7.5, loc='upper center', bbox_to_anchor=(.5, -.1), ncol=3)
ax.set_title('Fiestas decembrinas: el pico horario de la madrugada de Navidad y Año Nuevo contra las demás noches del invierno')
fig.tight_layout(); guardar(fig, 'H7_serie_10a_eventos.png')

# ---------- H8: O3 10 años (calidad del dato) ----------
fig, ax = plt.subplots(figsize=(12, 3.6))
so = d.set_index('fecha').O3_ppb
ax.plot(so.index, so.values, color='#2c7893', lw=.5, alpha=.6)
ro = so.rolling(30, min_periods=20, center=True).mean(); ax.plot(ro.index, ro.values, color=INK, lw=1.6, label='Media móvil de 30 días')
ax.axvline(pd.Timestamp('2017-05-19'), color='#a2434f', lw=1.2, ls='--')
pre = so[:'2017-05-18'].mean(); post = so['2017-05-19':].mean()
ax.text(pd.Timestamp('2017-06-15'), 205, f'Cambio de nivel el 19-may-2017\nantes {pre:.0f} ppb · después {post:.0f} ppb (promedio del máximo diario)', fontsize=7.5, color='#a2434f')
ax.axhline(58, color='#888', ls='--', lw=.8); ax.text(pd.Timestamp('2015-01-10'), 61, 'límite Buena (58 ppb)', fontsize=7, color='#555')
ax.set_ylabel('O₃ máximo horario del día (ppb)'); ax.set_ylim(0, 240); ax.legend(frameon=False, loc='upper right')
ax.set_title('O₃ diario 2015–2024: un salto abrupto en 2017 impide sostener una tendencia de 10 años')
guardar(fig, 'H8_ozono_10a.png')

# ---------- H9: meteorología ----------
fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.9), gridspec_kw={'width_ratios': [1.25, 1, .75]})
ax = axs[0]
C = COR[(COR.contaminante == 'PM10')]
vars_ = ['Viento', 'Humedad', 'Lluvia', 'Temperatura', 'NO₂ (tráfico)', 'CO (combustión)']; temps = ['todo el año', 'temporada seca', 'lluvias']
colt = {'todo el año': INK, 'temporada seca': ACC, 'lluvias': '#6c8ea4'}; w = .26
for k, t in enumerate(temps):
    vals = [C[(C.variable == v) & (C.temporada == t)].rho.values for v in vars_]
    vals = [v[0] if len(v) else np.nan for v in vals]
    ax.barh(np.arange(len(vars_)) + (k - 1) * w, vals, height=w, color=colt[t], alpha=.85, label=t)
ax.axvline(0, color='#888', lw=.8); ax.set_yticks(range(len(vars_)), vars_); ax.invert_yaxis(); ax.set_xlim(-.7, .7)
ax.set_xlabel('ρ de Spearman con PM₁₀ diario'); ax.legend(frameon=False, fontsize=7.5, loc='lower left'); ax.set_title('PM₁₀ y otras variables (días)')
ax = axs[1]
ax.bar(range(len(WSB)), WSB.mediana, color=INK, alpha=.8); ax.errorbar(range(len(WSB)), WSB.mediana, yerr=[WSB.mediana - WSB.p25, WSB.p75 - WSB.mediana], fmt='none', ecolor='#888', lw=1)
for i, (v, n) in enumerate(zip(WSB.mediana, WSB.n)): ax.text(i, 3, f'n={n}', ha='center', fontsize=6.5, color='white')
ax.set_xticks(range(len(WSB)), WSB.index); ax.set_xlabel('Viento promedio del día (m/s)'); ax.set_ylabel('PM₁₀ diario, mediana (µg/m³)')
ax.set_title('Más viento, menos PM₁₀')
ax = axs[2]
ax.bar([0, 1], [LL['sin lluvia (0 mm)'], LL['con lluvia (>1 mm)']], color=['#c9a27a', '#6c8ea4'])
ax.set_xticks([0, 1], [f"Sin lluvia\n(n={LL['n_sin']})", f"Con lluvia > 1 mm\n(n={LL['n_con']})"])
for i, v in enumerate([LL['sin lluvia (0 mm)'], LL['con lluvia (>1 mm)']]): ax.text(i, v + .6, f'{v:.0f}', ha='center')
ax.set_ylabel('PM₁₀ diario, mediana (µg/m³)'); ax.set_title('Días de lluvias (jun–oct)')
fig.tight_layout(); guardar(fig, 'H9_meteorologia_10a.png')

# ======================= cifras clave =======================
CIF = dict(
    meses_validos={p: int(OK[p].values.sum()) for p in OK}, anios_representativos=[int(y) for y in REP[REP.representativo].index],
    climatologia_pm10={int(k): round(float(v), 1) for k, v in clim.items()}, tendencia=TK,
    anomalias_anuales={int(y): (None if pd.isna(v) else float(v)) for y, v in REP.anomalia_media.items()},
    fiestas=FI.to_dict('records'), lluvia=LL, dow={int(k): round(float(v), 1) for k, v in DOW.items()},
    o3_cambio_2017={'antes': round(float(pre), 1), 'despues': round(float(post), 1)}, ano_nuevo_max_horario={str(k): (None if pd.isna(v) else float(v)) for k, v in ANO.items()},
    rh_meses_excluidos=[f'{a}-{m:02d}' for a, m in rh_bad], pp_excluida=PP_EXCL,
    pico_horario_seca=int(CIC.loc['seca'].mediana.idxmax()), pico_o3=int(O3H.idxmax()))
(PROC / 'cifras_historico.json').write_text(json.dumps(CIF, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
print(json.dumps(CIF, ensure_ascii=False, default=float)[:3000])
