"""Sprint 3 · Paso 3: modelo predictivo de PM10 a +1, +2 y +3 horas (estación TLA).

Entrada: data/processed/tla_horario_2015_2024.csv
Salida:  data/processed/modelo_*.csv, predicciones_2024.csv, figures/M1...M6 (*.png), models/*.joblib
Uso (desde la raíz del repositorio): python src/03_modelo.py

Diseño
  - Contaminante: PM10 (único con datos en 9 de los 10 años; ver reporte).
  - Estrategia directa: un modelo por horizonte (+1, +2 y +3 h). Sólo se usa información disponible
    en la hora de origen t (concentraciones y meteorología hasta t; calendario de la hora objetivo).
  - Partición temporal, sin mezclar horas:
        entrenamiento 2015-2022 · validación 2023 (elegir hiperparámetros) · prueba 2024 (evaluación final).
    El modelo final se reentrena con 2015-2023 y se evalúa UNA vez en 2024.
  - Modelo principal: HistGradientBoostingRegressor (gradient boosting por histogramas). Acepta huecos
    en las entradas sin rellenarlos, lo que respeta la regla de no interpolar del proyecto.
  - Comparación: persistencia (el valor de la hora t se repite) y regresión lineal Ridge.
  - Métricas: MAE, RMSE y R² sobre las horas de 2024 en que existen el valor observado de la hora
    objetivo y el de la hora de origen (el mismo conjunto para los tres modelos).
"""
from pathlib import Path
import json, time
import numpy as np, pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

RAIZ = Path(__file__).resolve().parents[1]
PROC, FIG, MOD = RAIZ / 'data' / 'processed', RAIZ / 'figures', RAIZ / 'models'
FIG.mkdir(exist_ok=True); MOD.mkdir(exist_ok=True)
HORIZONTES = (1, 2, 3)
SEMILLA = 0
UMBRAL_ALERTA = 60          # µg/m³ en la hora: límite superior de "Aceptable" (criterio operativo del equipo)
INK, MUTED, GRIS = '#1f3d33', '#66716a', '#d3d7db'
CH = {1: '#b4561a', 2: '#e08a3c', 3: '#f2bd85'}                    # horizontes: una sola tonalidad, de oscuro a claro
CM = {'Gradient boosting': '#b4561a', 'Ridge (lineal)': '#6c8ea4', 'Persistencia': '#9aa39c'}
MES = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'axes.titlesize': 10, 'axes.titlelocation': 'left'})
def guardar(fig, nombre): fig.savefig(FIG / nombre, dpi=170, bbox_inches='tight'); plt.close(fig)
def metricas(y, p): return dict(MAE=mean_absolute_error(y, p), RMSE=mean_squared_error(y, p) ** .5, R2=r2_score(y, p), n=len(y))

# ======================= 1. variables de entrada (sólo información hasta la hora t) =======================
h = pd.read_csv(PROC / 'tla_horario_2015_2024.csv', parse_dates=['fecha_hora']).set_index('fecha_hora').sort_index()
assert h.index.is_unique and (h.index.to_series().diff().dropna() == pd.Timedelta('1h')).all(), 'la malla horaria no es continua'
y = h.PM10
PP = h.PP.where(~h.anio.isin([2017, 2023]))          # lluvia no plausible en 2017 y 2023 (misma regla del análisis histórico)
X0 = pd.DataFrame(index=h.index)
for k in range(24): X0[f'pm10_l{k}'] = y.shift(k)                      # PM10 de las últimas 24 horas
for w in (3, 6, 12, 24): X0[f'pm10_m{w}'] = y.rolling(w, min_periods=max(2, w // 2)).mean()
X0['pm10_sd6'] = y.rolling(6, min_periods=3).std()
X0['pm10_d1'] = y - y.shift(1); X0['pm10_d3'] = y - y.shift(3)
X0['ws'] = h.WS; X0['ws_m3'] = h.WS.rolling(3, min_periods=2).mean(); X0['ws_d3'] = h.WS - h.WS.shift(3)
X0['pp_s3'] = PP.rolling(3, min_periods=2).sum(); X0['pp_s24'] = PP.rolling(24, min_periods=18).sum()
X0['o3'] = h.O3 * 1000; X0['o3_d1'] = X0.o3 - X0.o3.shift(1)
# No se usan: humedad (sensor atorado desde ago-2023), temperatura (sin datos en 2021 y 2024),
# dirección del viento (sin datos en 2024) ni PM2.5 (sólo 3 de los 10 años).

def construir(H):
    F = X0.copy(); tt = F.index + pd.Timedelta(hours=H)                # calendario de la hora objetivo
    F['hora_obj'] = tt.hour; F['hora_sin'] = np.sin(2 * np.pi * tt.hour / 24); F['hora_cos'] = np.cos(2 * np.pi * tt.hour / 24)
    F['dia_semana'] = tt.dayofweek; F['mes_obj'] = tt.month
    F['doy_sin'] = np.sin(2 * np.pi * tt.dayofyear / 365.25); F['doy_cos'] = np.cos(2 * np.pi * tt.dayofyear / 365.25)
    md = tt.strftime('%m-%d'); F['temporada_fiestas'] = ((md >= '12-12') | (md <= '01-06')).astype(int)
    F['pm10_semana_misma_hora'] = y.shift(168 - H)          # (la de ayer a la hora objetivo ya es pm10_l{24-H})
    F['y'] = y.shift(-H); F['t_obj'] = tt
    return F

NOMBRES = {'pm10_l0': 'PM₁₀ de la hora t', 'pm10_l1': 'PM₁₀ de t−1', 'pm10_l2': 'PM₁₀ de t−2', 'pm10_m3': 'Media de 3 h', 'pm10_m6': 'Media de 6 h',
           'pm10_m12': 'Media de 12 h', 'pm10_m24': 'Media de 24 h', 'pm10_d1': 'Cambio en la última hora', 'pm10_d3': 'Cambio en 3 h',
           'pm10_sd6': 'Variabilidad de 6 h', 'hora_obj': 'Hora del día objetivo', 'hora_sin': 'Hora (seno)', 'hora_cos': 'Hora (coseno)',
           'pm10_ayer_misma_hora': 'PM₁₀ ayer a la misma hora', 'pm10_semana_misma_hora': 'PM₁₀ hace una semana', 'ws': 'Viento',
           'ws_m3': 'Viento (media 3 h)', 'ws_d3': 'Cambio de viento 3 h', 'o3': 'O₃ de la hora t', 'o3_d1': 'Cambio de O₃', 'mes_obj': 'Mes',
           'doy_sin': 'Época del año (seno)', 'doy_cos': 'Época del año (coseno)', 'dia_semana': 'Día de la semana', 'pp_s3': 'Lluvia 3 h',
           'pp_s24': 'Lluvia 24 h', 'temporada_fiestas': 'Temporada de fiestas'}
def etiqueta(c, H=1):
    if c == f'pm10_l{24 - H}': return 'PM₁₀ de ayer a la hora objetivo'
    if c.startswith('pm10_l') and c[6:].isdigit() and int(c[6:]) > 2: return f'PM₁₀ de hace {c[6:]} h'
    return NOMBRES.get(c, c)

# ======================= 2. ajuste, validación y prueba =======================
GRID = [dict(max_leaf_nodes=m, min_samples_leaf=s, l2_regularization=l) for m in (15, 31, 63) for s in (20, 60) for l in (0.0, 1.0)]
def hgb(**kw): return HistGradientBoostingRegressor(loss='squared_error', learning_rate=.05, max_iter=800, early_stopping=True,
                                                    validation_fraction=.1, n_iter_no_change=30, random_state=SEMILLA, **kw)
def ridge(a): return make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(), Ridge(alpha=a))

MET, BUSQ, PRED, RES_VAL, IMP, CFG = [], [], {}, {}, {}, {}
for H in HORIZONTES:
    t0 = time.time()
    F = construir(H); anio = F.t_obj.dt.year
    cols = [c for c in F.columns if c not in ('y', 't_obj')]
    tr = F[(anio <= 2022) & F.y.notna()]
    eva = lambda yr: F[(anio == yr) & F.y.notna() & F.pm10_l0.notna()]     # mismo conjunto para todos los modelos
    va, te = eva(2023), eva(2024)
    # --- búsqueda de hiperparámetros en validación (2023) ---
    mejor = None
    for cfg in GRID:
        m = hgb(**cfg).fit(tr[cols], tr.y); p = np.clip(m.predict(va[cols]), 0, None)
        r = metricas(va.y, p); BUSQ.append(dict(H=H, modelo='HGB', **cfg, **r, iter=m.n_iter_))
        if mejor is None or r['RMSE'] < mejor[0]: mejor = (r['RMSE'], cfg, m, p)
    best_a = None
    for a in (0.1, 1, 10, 100, 1000):
        m = ridge(a).fit(tr[cols], tr.y); p = np.clip(m.predict(va[cols]), 0, None); r = metricas(va.y, p)
        BUSQ.append(dict(H=H, modelo='Ridge', alpha=a, **r))
        if best_a is None or r['RMSE'] < best_a[0]: best_a = (r['RMSE'], a, p)
    CFG[H] = dict(hgb=mejor[1], ridge_alpha=best_a[1])
    # métricas de validación (modelos entrenados sólo con 2015-2022)
    for nombre, p in (('Gradient boosting', mejor[3]), ('Ridge (lineal)', best_a[2]), ('Persistencia', va.pm10_l0.values)):
        MET.append(dict(conjunto='validación 2023', H=H, modelo=nombre, **metricas(va.y, p)))
    # residuos de validación para el intervalo de predicción (en escala logarítmica, crece con el nivel)
    RES_VAL[H] = np.log1p(va.y.values) - np.log1p(mejor[3])
    # --- modelo final: se reentrena con 2015-2023 y se evalúa una sola vez en 2024 ---
    trf = F[(anio <= 2023) & F.y.notna()]
    mf = hgb(**mejor[1]).fit(trf[cols], trf.y); rf = ridge(best_a[1]).fit(trf[cols], trf.y)
    joblib.dump(dict(modelo=mf, columnas=cols, horizonte=H), MOD / f'hgb_pm10_h{H}.joblib', compress=3)
    p_hgb = np.clip(mf.predict(te[cols]), 0, None); p_rid = np.clip(rf.predict(te[cols]), 0, None); p_per = te.pm10_l0.values
    for nombre, p in (('Gradient boosting', p_hgb), ('Ridge (lineal)', p_rid), ('Persistencia', p_per)):
        MET.append(dict(conjunto='prueba 2024', H=H, modelo=nombre, **metricas(te.y, p)))
    q10, q90 = np.quantile(RES_VAL[H], [.10, .90])
    PRED[H] = pd.DataFrame({'t_origen': te.index, 't_obj': te.t_obj.values, 'obs': te.y.values, 'obs_origen': p_per,
                            'pred': p_hgb, 'pred_ridge': p_rid, 'lo80': np.expm1(np.log1p(p_hgb) + q10), 'hi80': np.expm1(np.log1p(p_hgb) + q90)})
    # predicción para TODAS las horas objetivo de 2024 con entradas disponibles (para el tablero, aunque falte el observado)
    allp = F[(anio == 2024)]
    PRED[f'todas_{H}'] = pd.Series(np.clip(mf.predict(allp[cols]), 0, None), index=allp.t_obj.values)
    # importancia por permutación (en 2024, muestra fija)
    if H in (1, 3):
        smp = te.sample(min(6000, len(te)), random_state=SEMILLA)
        pi = permutation_importance(mf, smp[cols], smp.y, n_repeats=5, random_state=SEMILLA, scoring='neg_mean_absolute_error')
        IMP[H] = pd.Series(pi.importances_mean, index=cols).sort_values(ascending=False)
    print(f'H+{H}: listo en {time.time() - t0:.0f} s · mejor HGB {mejor[1]} · Ridge alpha {best_a[1]}', flush=True)

MET = pd.DataFrame(MET)
pers = MET[MET.modelo == 'Persistencia'].set_index(['conjunto', 'H']).RMSE
MET['mejora_RMSE_vs_persistencia_%'] = [(1 - r.RMSE / pers[(r.conjunto, r.H)]) * 100 for r in MET.itertuples()]
MET.round(4).to_csv(PROC / 'modelo_metricas.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(BUSQ).round(4).to_csv(PROC / 'modelo_busqueda_hiperparametros.csv', index=False, encoding='utf-8-sig')
print(MET.round(3).to_string())

# ======================= 3. análisis del error en 2024 =======================
P = pd.concat([PRED[H].assign(H=H) for H in HORIZONTES], ignore_index=True)
P['error'] = P.pred - P.obs; P['abs'] = P.error.abs(); P['err_per'] = P.obs_origen - P.obs
P['banda'] = pd.cut(P.obs, [-1, 45, 60, 132, 1e4], labels=['Buena ≤45', 'Aceptable 45–60', 'Mala 60–132', 'Muy mala >132'])
P['cambio'] = (P.obs - P.obs_origen).abs()
P['tipo_cambio'] = pd.cut(P.cambio, [-1, 10, 30, 1e4], labels=['estable (<10)', 'moderado (10–30)', 'fuerte (≥30)'])
P['hora'] = pd.to_datetime(P.t_obj).dt.hour; P['mes'] = pd.to_datetime(P.t_obj).dt.month
P['dentro80'] = (P.obs >= P.lo80) & (P.obs <= P.hi80)
P.round(2).to_csv(PROC / 'predicciones_2024.csv', index=False, encoding='utf-8-sig')

POR_BANDA = P.groupby(['H', 'banda'], observed=False).agg(n=('obs', 'size'), MAE=('abs', 'mean'), sesgo=('error', 'mean')).round(2)
POR_CAMBIO = P.groupby(['H', 'tipo_cambio'], observed=False).agg(n=('obs', 'size'), MAE_modelo=('abs', 'mean'),
                                                                  MAE_persistencia=('err_per', lambda e: e.abs().mean()), sesgo=('error', 'mean')).round(2)
POR_HORA = P.groupby(['H', 'hora']).agg(MAE=('abs', 'mean'), sesgo=('error', 'mean')).round(2)
POR_MES = P.groupby(['H', 'mes']).agg(n=('obs', 'size'), MAE=('abs', 'mean'), sesgo=('error', 'mean'), cobertura80=('dentro80', 'mean')).round(3)
COBERTURA = P.groupby('H').dentro80.mean().round(3)
ALERTA = []
for H in HORIZONTES:
    s = P[P.H == H]; obs_a = s.obs > UMBRAL_ALERTA
    for nombre, pa in (('Gradient boosting', s.pred > UMBRAL_ALERTA), ('Persistencia', s.obs_origen > UMBRAL_ALERTA)):
        tp = (pa & obs_a).sum(); fp = (pa & ~obs_a).sum(); fn = (~pa & obs_a).sum()
        ALERTA.append(dict(H=H, modelo=nombre, horas_observadas_sobre_umbral=int(obs_a.sum()), aciertos=int(tp), falsas_alarmas=int(fp), omisiones=int(fn),
                           POD=tp / (tp + fn), FAR=fp / (tp + fp) if tp + fp else np.nan, CSI=tp / (tp + fp + fn)))
ALERTA = pd.DataFrame(ALERTA)
for nombre, T in (('modelo_error_por_banda', POR_BANDA), ('modelo_error_por_cambio', POR_CAMBIO), ('modelo_error_por_hora', POR_HORA), ('modelo_error_por_mes', POR_MES)):
    T.to_csv(PROC / f'{nombre}.csv', encoding='utf-8-sig')
ALERTA.round(3).to_csv(PROC / 'modelo_alertas.csv', index=False, encoding='utf-8-sig')
pd.DataFrame({H: IMP[H].head(15) for H in IMP}).round(3).to_csv(PROC / 'modelo_importancia_permutacion.csv', encoding='utf-8-sig')
print(POR_BANDA.to_string()); print(POR_CAMBIO.to_string()); print(ALERTA.round(2).to_string()); print('cobertura 80 %:', COBERTURA.to_dict())

# ======================= 4. figuras =======================
T = MET[MET.conjunto == 'prueba 2024']
# ---------- M1: observado vs predicho ----------
fig, axs = plt.subplots(1, 3, figsize=(13, 4.3), sharex=True, sharey=True)
lim = 260
for ax, H in zip(axs, HORIZONTES):
    s = PRED[H]; r = T[(T.H == H) & (T.modelo == 'Gradient boosting')].iloc[0]
    hb = ax.hexbin(s.obs, s.pred, gridsize=45, extent=(0, lim, 0, lim), mincnt=1, cmap='Oranges', bins='log', linewidths=0)
    ax.plot([0, lim], [0, lim], color=INK, lw=1, ls='--')
    ax.text(5, lim - 12, f"MAE {r.MAE:.1f} · RMSE {r.RMSE:.1f} · R² {r.R2:.2f}\nn = {int(r.n):,} horas".replace(',', ' '), fontsize=8, va='top')
    ax.text(60, 215, 'arriba de la línea:\nsobreestima', ha='center', fontsize=7.5, color=MUTED)
    ax.text(205, 30, 'abajo de la línea:\nsubestima', ha='center', fontsize=7.5, color=MUTED)
    ax.set_title(f'+{H} hora{"s" if H > 1 else ""}'); ax.set_xlabel('PM₁₀ observado (µg/m³)'); ax.set_xlim(0, lim); ax.set_ylim(0, lim)
axs[0].set_ylabel('PM₁₀ predicho (µg/m³)')
cb = fig.colorbar(hb, ax=axs, shrink=.8, pad=.01); cb.set_label('horas (escala log)')
fig.suptitle('Valores observados contra predichos en 2024 (prueba) · la línea punteada es el acierto perfecto', fontweight='bold', x=.01, ha='left', y=1.02)
guardar(fig, 'M1_observado_vs_predicho.png')

# ---------- M2: series con predicciones +1, +2, +3 ----------
TODO = pd.DataFrame({'obs': y['2024']})
for H in HORIZONTES: TODO[f'p{H}'] = PRED[f'todas_{H}'].reindex(TODO.index)
lo1 = PRED[1].set_index('t_obj').lo80.reindex(TODO.index); hi1 = PRED[1].set_index('t_obj').hi80.reindex(TODO.index)
# ventana con el cambio horario más fuerte del año (con datos completos) y una semana de lluvias
cob = TODO.obs.notna().rolling(24 * 5).mean()
salto = TODO.obs.diff().abs().rolling(24 * 5).sum().where(cob > .95)
fin_a = salto['2024-11-01':].idxmax(); ini_a = fin_a - pd.Timedelta(hours=24 * 5 - 1)
ini_b = pd.Timestamp('2024-07-15'); fin_b = ini_b + pd.Timedelta(hours=24 * 5 - 1)
fig, axs = plt.subplots(2, 1, figsize=(13, 6.6))
for ax, (a, b, tit) in zip(axs, ((ini_a, fin_a, 'Temporada seca (la ventana de 5 días con más cambios bruscos de nov–dic 2024)'), (ini_b, fin_b, 'Temporada de lluvias (15–19 de julio de 2024)'))):
    s = TODO[a:b]
    ax.fill_between(s.index, lo1[a:b], hi1[a:b], color=CH[1], alpha=.12, lw=0, label='Intervalo 80 % de +1 h')
    for H in (3, 2, 1): ax.plot(s.index, s[f'p{H}'], color=CH[H], lw=1.6 if H == 1 else 1.2, label=f'Predicción +{H} h')
    ax.plot(s.index, s.obs, color=INK, lw=2, label='Observado', zorder=5)
    ax.axhline(UMBRAL_ALERTA, color='#a2434f', ls=':', lw=1); ax.text(s.index[0], UMBRAL_ALERTA + 2, f'umbral de alerta {UMBRAL_ALERTA}', fontsize=7, color='#a2434f')
    ax.set_title(tit); ax.set_ylabel('PM₁₀ (µg/m³)'); ax.set_ylim(0, max(60, np.nanmax(s[['obs', 'p1', 'p2', 'p3']].values)) * 1.12)
axs[0].legend(frameon=False, ncol=5, loc='upper center', bbox_to_anchor=(.5, -.12), fontsize=8)
fig.tight_layout(); guardar(fig, 'M2_series_predicciones.png')
VENTANA_A = (str(ini_a), str(fin_a))

# ---------- M3: métricas por horizonte y modelo ----------
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
modelos = ['Gradient boosting', 'Ridge (lineal)', 'Persistencia']; w = .26
for ax, met, tit in zip(axs, ['MAE', 'RMSE', 'R2'], ['MAE (µg/m³) · menor es mejor', 'RMSE (µg/m³) · menor es mejor', 'R² · mayor es mejor']):
    for k, mo in enumerate(modelos):
        vals = [T[(T.H == H) & (T.modelo == mo)][met].iloc[0] for H in HORIZONTES]
        b = ax.bar(np.arange(3) + (k - 1) * w, vals, w, color=CM[mo], label=mo)
        for xi, v in zip(np.arange(3) + (k - 1) * w, vals): ax.text(xi, v + (0.01 if met == 'R2' else .4), f'{v:.2f}' if met == 'R2' else f'{v:.1f}', ha='center', fontsize=6.8)
    ax.set_xticks(range(3), ['+1 h', '+2 h', '+3 h']); ax.set_title(tit)
    if met == 'R2': ax.set_ylim(0, 1)
axs[0].legend(frameon=False, fontsize=7.5, loc='upper left')
fig.suptitle('Desempeño en 2024 (prueba): el error crece con el horizonte; el modelo supera a la persistencia en los tres', fontweight='bold', x=.01, ha='left', y=1.03)
fig.tight_layout(); guardar(fig, 'M3_metricas_horizonte.png')

# ---------- M4: comportamiento del error ----------
fig, axs = plt.subplots(1, 3, figsize=(13.5, 4), gridspec_kw={'width_ratios': [.8, 1.3, 1.2]})
ax = axs[0]
bp = ax.boxplot([P[P.H == H].error for H in HORIZONTES], widths=.55, patch_artist=True, showfliers=False, medianprops=dict(color='#222'))
for b, H in zip(bp['boxes'], HORIZONTES): b.set_facecolor(CH[H])
ax.axhline(0, color=INK, lw=.8); ax.set_xticks([1, 2, 3], ['+1 h', '+2 h', '+3 h']); ax.set_ylabel('Predicho − observado (µg/m³)')
ax.set_title('Distribución del error\n(sin atípicos)')
ax = axs[1]
bandas = list(POR_BANDA.index.levels[1]); w = .26
for k, H in enumerate(HORIZONTES):
    v = POR_BANDA.loc[H].sesgo.values; ax.bar(np.arange(len(bandas)) + (k - 1) * w, v, w, color=CH[H], label=f'+{H} h')
ax.axhline(0, color=INK, lw=.8); ax.set_xticks(range(len(bandas)), bandas, fontsize=8); ax.set_ylabel('Sesgo medio (µg/m³)')
ns = POR_BANDA.loc[1].n.values
for i, n in enumerate(ns): ax.text(i, ax.get_ylim()[0] * .97, f'n={n} h', ha='center', fontsize=7, color=MUTED)
ax.legend(frameon=False, fontsize=7.5, loc='center left'); ax.set_title('Sesgo según el nivel observado\n(negativo = el modelo se queda corto)')
ax = axs[2]
for H in HORIZONTES:
    s = POR_HORA.loc[H]; ax.plot(s.index, s.MAE, color=CH[H], lw=2, label=f'+{H} h')
ax.set_xticks(range(0, 24, 3)); ax.set_xlabel('Hora objetivo'); ax.set_ylabel('MAE (µg/m³)'); ax.legend(frameon=False, fontsize=7.5)
ax.set_title('Error por hora del día')
fig.tight_layout(); guardar(fig, 'M4_comportamiento_error.png')

# ---------- M5: cambios importantes ----------
fig, axs = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={'width_ratios': [1.1, 1]})
ax = axs[0]
tipos = list(POR_CAMBIO.index.levels[1]); w = .13
for k, H in enumerate(HORIZONTES):
    s = POR_CAMBIO.loc[H]
    ax.bar(np.arange(3) + (2 * k - 2.5) * w, s.MAE_modelo, w, color=CH[H], label=f'Modelo +{H} h')
    ax.bar(np.arange(3) + (2 * k - 1.5) * w, s.MAE_persistencia, w, color=CH[H], alpha=.35, hatch='//', ec='white', label=f'Persistencia +{H} h')
ax.set_xticks(range(3), [f'{t}\n(n={int(POR_CAMBIO.loc[1].n[t])} con +1 h)' for t in tipos], fontsize=8)
ax.set_ylabel('MAE (µg/m³)'); ax.legend(frameon=False, fontsize=7, ncol=3, loc='upper left')
ax.set_title('Error según el tamaño del cambio real entre t y t+h (µg/m³)')
ax = axs[1]
# caso de estudio: la subida más rápida de 2024 con datos completos
d3 = (TODO.obs - TODO.obs.shift(3)); okw = TODO.obs.notna().rolling(30).sum() >= 29
t_pico = d3.where(okw).idxmax(); a, b = t_pico - pd.Timedelta(hours=14), t_pico + pd.Timedelta(hours=10)
s = TODO[a:b]
for H in (3, 2, 1): ax.plot(s.index, s[f'p{H}'], color=CH[H], lw=1.6, marker='o', ms=3, label=f'+{H} h')
ax.plot(s.index, s.obs, color=INK, lw=2.2, marker='o', ms=3.5, label='Observado', zorder=5)
ax.set_title(f'Caso: subida rápida del {t_pico.day} de {MES[t_pico.month - 1].lower()} de 2024 (+{d3[t_pico]:.0f} µg/m³ en 3 h)')
ax.set_ylabel('PM₁₀ (µg/m³)'); ax.legend(frameon=False, fontsize=7.5); ax.tick_params(axis='x', labelsize=7.5)
import matplotlib.dates as mdates; ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %Hh'))
fig.tight_layout(); guardar(fig, 'M5_cambios_importantes.png')
CASO = dict(t_pico=str(t_pico), subida_3h=float(d3[t_pico]))

# ---------- M6: importancia de variables y error mensual ----------
fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.2), gridspec_kw={'width_ratios': [1, 1, 1.1]})
for ax, H in zip(axs[:2], (1, 3)):
    s = IMP[H].head(10)[::-1]
    ax.barh([etiqueta(c, H) for c in s.index], s.values, color=CH[H])
    ax.set_xlabel('Aumento del MAE al desordenar la variable (µg/m³)'); ax.set_title(f'Variables más útiles · +{H} h')
ax = axs[2]
for H in HORIZONTES:
    s = POR_MES.loc[H]; ax.plot(s.index, s.MAE, color=CH[H], lw=2, marker='o', ms=3, label=f'+{H} h')
ax.set_xticks(range(1, 13), [m[0] for m in MES]); ax.set_ylabel('MAE (µg/m³)'); ax.legend(frameon=False, fontsize=7.5)
ax.set_title('Error por mes de 2024')
fig.tight_layout(); guardar(fig, 'M6_importancia_y_error_mensual.png')

# ======================= 5. salida para el tablero y cifras =======================
CIF = dict(config=CFG, metricas=MET.round(4).to_dict('records'), cobertura80=COBERTURA.to_dict(), alertas=ALERTA.round(4).to_dict('records'),
           por_banda=POR_BANDA.reset_index().astype({'banda': str}).to_dict('records'), por_cambio=POR_CAMBIO.reset_index().astype({'tipo_cambio': str}).to_dict('records'),
           importancia={H: {etiqueta(k, H): round(float(v), 3) for k, v in IMP[H].head(10).items()} for H in IMP},
           ventana_seca=VENTANA_A, caso=CASO, umbral_alerta=UMBRAL_ALERTA,
           n_entrenamiento_final={H: int(construir(H).pipe(lambda F: ((F.t_obj.dt.year <= 2023) & F.y.notna()).sum())) for H in HORIZONTES})
(PROC / 'cifras_modelo.json').write_text(json.dumps(CIF, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
TODO['lo1'] = lo1; TODO['hi1'] = hi1
for H in (2, 3):
    TODO[f'lo{H}'] = PRED[H].set_index('t_obj').lo80.reindex(TODO.index); TODO[f'hi{H}'] = PRED[H].set_index('t_obj').hi80.reindex(TODO.index)
q = {H: np.quantile(RES_VAL[H], [.10, .90]).tolist() for H in HORIZONTES}
TODO.round(1).to_csv(PROC / 'serie_2024_observado_predicho.csv', encoding='utf-8-sig')
(PROC / 'intervalos_log_residuos.json').write_text(json.dumps(q), encoding='utf-8')
print('listo')
