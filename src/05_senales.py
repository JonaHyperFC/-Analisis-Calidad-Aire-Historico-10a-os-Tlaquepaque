"""Sprint 3 · Paso 5: análisis de señales del PM10 (técnicas de la ruta "Core Signal Processing
Techniques in MATLAB" de MATLAB Academy, aplicadas en Python con SciPy).

  1. Generación y remuestreo: la serie horaria se remuestrea a diaria, semanal y mensual con las reglas
     de validez del proyecto (18 h por día, 75 % de días por mes). Se genera una señal sintética con los
     ciclos conocidos para comprobar que el método los recupera.
  2. Análisis espectral: periodograma de Lomb-Scargle, que acepta huecos (no se interpola nada).
  3. Tiempo-frecuencia: periodograma por ventanas de 30 días (espectrograma) para ver cómo cambia
     la fuerza del ciclo diario a lo largo de 10 años.
  4. Diseño y análisis de filtros: filtro Butterworth de fase cero aplicado sólo a tramos continuos
     (sin huecos) para separar la componente lenta (días a semanas) del ciclo diario.

Entrada: data/processed/tla_horario_2015_2024.csv
Salida:  figures/S1...S4 (*.png), data/processed/senales_*.csv y cifras_senales.json
Uso (desde la raíz del repositorio): python src/05_senales.py
"""
from pathlib import Path
import json
import numpy as np, pandas as pd
from scipy import signal
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

RAIZ = Path(__file__).resolve().parents[1]
PROC, FIG = RAIZ / 'data' / 'processed', RAIZ / 'figures'
INK, ACC, AZ, GRIS = '#1f3d33', '#d9822b', '#2c7893', '#d3d7db'
MES = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'axes.titlesize': 10, 'axes.titlelocation': 'left'})
def guardar(fig, n): fig.savefig(FIG / n, dpi=170, bbox_inches='tight'); plt.close(fig)
def lomb(t, x, w, bloque=40):
    """Periodograma de Lomb-Scargle normalizado, por bloques de frecuencias para no saturar la memoria."""
    return np.concatenate([signal.lombscargle(t, x, w[i:i + bloque], normalize=True) for i in range(0, len(w), bloque)])

h = pd.read_csv(PROC / 'tla_horario_2015_2024.csv', parse_dates=['fecha_hora']).set_index('fecha_hora')
y = h.PM10
t_h = ((h.index - h.index[0]) / pd.Timedelta('1h')).values.astype(float)      # tiempo en horas
ok = y.notna().values

# ======================= 1. remuestreo con reglas de validez =======================
dia = y.resample('D').mean().where(y.resample('D').count() >= 18)              # NOM-172, 5.2.5.4
sem = dia.resample('W').mean().where(dia.resample('W').count() >= 5)            # semana con >= 5 de 7 días
mes = dia.resample('MS').mean().where(dia.resample('MS').count() / dia.resample('MS').size() >= .75)
REM = pd.DataFrame({'serie': ['horaria', 'diaria', 'semanal', 'mensual'],
                    'puntos_totales': [len(y), len(dia), len(sem), len(mes)],
                    'puntos_validos': [int(y.notna().sum()), int(dia.notna().sum()), int(sem.notna().sum()), int(mes.notna().sum())],
                    'desv_est': [y.std(), dia.std(), sem.std(), mes.std()]}).round(1)
REM.to_csv(PROC / 'senales_remuestreo.csv', index=False, encoding='utf-8-sig')

# ======================= 2. análisis espectral (Lomb-Scargle) =======================
periodos = np.unique(np.concatenate([np.geomspace(4, 24 * 400, 1200), [8, 12, 24, 168, 24 * 365.25]]))   # horas
w = 2 * np.pi / periodos
yc = y.values[ok] - y.values[ok].mean()
pot = lomb(t_h[ok], yc, w)
# señal sintética con los mismos huecos: ciclos de 24 h, 12 h, 7 d y 1 año + ruido -> el método debe recuperarlos
rng = np.random.default_rng(0)
sint = (20 * np.cos(2 * np.pi * t_h / 24) + 8 * np.cos(2 * np.pi * t_h / 12) + 4 * np.cos(2 * np.pi * t_h / 168)
        + 15 * np.cos(2 * np.pi * t_h / (24 * 365.25)) + rng.normal(0, 15, len(t_h)))
pot_s = lomb(t_h[ok], sint[ok] - sint[ok].mean(), w)
def pico(p, lo, hi):
    m = (periodos >= lo) & (periodos <= hi); i = np.argmax(np.where(m, p, -1)); return periodos[i], p[i]
BANDAS = [('12 h (semidiario)', 10, 14), ('24 h (diario)', 20, 28), ('7 días (semanal)', 150, 190), ('1 año (estacional)', 24 * 300, 24 * 400)]
ref = np.median(pot[(periodos > 30) & (periodos < 140)])       # nivel de fondo entre 1.3 y 6 días
PIC = pd.DataFrame([dict(ciclo=n, periodo_h=round(pico(pot, a, b)[0], 1), potencia=pico(pot, a, b)[1], pct_varianza=100 * pico(pot, a, b)[1],
                         veces_sobre_fondo=pico(pot, a, b)[1] / ref, potencia_sintetica=pico(pot_s, a, b)[1]) for n, a, b in BANDAS])
PIC.round(4).to_csv(PROC / 'senales_picos_espectrales.csv', index=False, encoding='utf-8-sig')
print(PIC.round(3).to_string())

# ======================= 3. tiempo-frecuencia (espectrograma de ventanas de 30 días) =======================
P_TF = np.geomspace(6, 24 * 10, 120)
inicios = pd.date_range('2015-01-01', '2024-12-01', freq='15D')
TF, cent, frac = [], [], []
for a in inicios:
    b = a + pd.Timedelta('30D'); s = y[a:b - pd.Timedelta('1h')]
    f = s.notna().mean(); cent.append(a + pd.Timedelta('15D')); frac.append(f)
    if f < .75: TF.append(np.full(len(P_TF), np.nan)); continue                # misma regla del 75 %
    ss = s.dropna(); tt = ((ss.index - a) / pd.Timedelta('1h')).values
    TF.append(lomb(tt, ss.values - ss.values.mean(), 2 * np.pi / P_TF))
TF = np.array(TF).T
i24 = np.argmin(abs(P_TF - 24)); i12 = np.argmin(abs(P_TF - 12))
FUERZA = pd.DataFrame({'centro': cent, 'cobertura': np.round(frac, 3), 'potencia_24h': TF[i24], 'potencia_12h': TF[i12]})
FUERZA['mes'] = FUERZA.centro.dt.month
FUERZA.to_csv(PROC / 'senales_ciclo_diario_ventanas.csv', index=False, encoding='utf-8-sig')
f24_mes = FUERZA.groupby('mes').potencia_24h.median(); f12_mes = FUERZA.groupby('mes').potencia_12h.median()

# ======================= 4. filtros (Butterworth de fase cero en tramos continuos) =======================
fs = 1.0                                            # 1 muestra por hora
b_lp, a_lp = signal.butter(4, 1 / 48, btype='low', fs=fs)                 # pasa-bajas: periodos > 48 h
b_bp, a_bp = signal.butter(3, [1 / 30, 1 / 10], btype='band', fs=fs)      # pasa-banda: ciclo diario (10-30 h: armónicos de 24 y 12 h)
wf, hf_lp = signal.freqz(b_lp, a_lp, worN=4096, fs=fs); _, hf_bp = signal.freqz(b_bp, a_bp, worN=4096, fs=fs)
grupo = (y.notna() != y.notna().shift()).cumsum()
tramos = y.notna().groupby(grupo).agg(['first', 'size']); tramos = tramos[tramos['first']]
lento = pd.Series(np.nan, index=y.index); diario = pd.Series(np.nan, index=y.index)
MIN_TRAMO = 24 * 30
usados = 0
for g_id, r in tramos.iterrows():
    if r['size'] < MIN_TRAMO: continue
    s = y[grupo == g_id]; usados += len(s)
    lento[s.index] = signal.filtfilt(b_lp, a_lp, s.values); diario[s.index] = signal.filtfilt(b_bp, a_bp, s.values)
FIL = pd.DataFrame({'PM10': y, 'componente_lenta': lento.round(1), 'ciclo_diario': diario.round(1)})
FIL.to_csv(PROC / 'senales_componentes_filtradas.csv', encoding='utf-8-sig')
v = FIL.dropna()
var_lenta = v.componente_lenta.var() / v.PM10.var(); var_diaria = v.ciclo_diario.var() / v.PM10.var()
amp_mes = (FIL.ciclo_diario.groupby(FIL.index.month).std() * 2 ** .5)     # amplitud aproximada del ciclo diario por mes
print('fracción de varianza: lenta', round(var_lenta, 2), 'diaria', round(var_diaria, 2), 'horas filtradas', usados)

# ======================= figuras =======================
# S1: remuestreo
fig, axs = plt.subplots(4, 1, figsize=(13, 7.4), sharex=True)
seg = slice('2023-01-01', '2023-12-31')
for ax, s, nom, c, lw in zip(axs, [y[seg], dia[seg], sem[seg], mes[seg]], ['Horaria', 'Diaria (≥ 18 h)', 'Semanal (≥ 5 días)', 'Mensual (≥ 75 % de días)'],
                             [GRIS, INK, AZ, ACC], [.5, 1, 1.6, 2]):
    if nom.startswith('Mensual'):
        s = pd.concat([s, pd.Series([s.iloc[-1]], index=[s.index[-1] + pd.offsets.MonthBegin(1)])])   # cierra el último escalón
        ax.step(s.index, s.values, where='post', color=c, lw=lw)
    else: ax.plot(s.index, s.values, color='#9aa39c' if nom == 'Horaria' else c, lw=lw)
    ax.set_ylabel('µg/m³'); ax.set_title(f'{nom} · desviación estándar {s.std():.0f} µg/m³', fontsize=9)
axs[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b'))
fig.suptitle('Remuestreo de PM₁₀ en 2023: al agregar se filtran las variaciones rápidas y queda la estacional', fontweight='bold', x=.01, ha='left', y=1.0)
fig.tight_layout(); guardar(fig, 'S1_remuestreo.png')

# S2: espectro
fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={'width_ratios': [1.6, 1]})
ax = axs[0]
ax.loglog(periodos / 24, pot, color=INK, lw=1.2, label='PM₁₀ observado (2015–2024)')
ax.loglog(periodos / 24, pot_s, color=ACC, lw=1, alpha=.6, label='Señal sintética de prueba (mismos huecos)')
for (n, a, b), r in zip(BANDAS, PIC.itertuples()):
    ax.annotate(n, (r.periodo_h / 24, r.potencia), xytext=(0, 12), textcoords='offset points', ha='center', fontsize=8, arrowprops=dict(arrowstyle='-', lw=.6))
ax.set_xlabel('Periodo (días, escala log)'); ax.set_ylabel('Potencia normalizada (log)'); ax.legend(frameon=False, fontsize=8, loc='lower right')
ax.set_title('Periodograma de Lomb-Scargle del PM₁₀ horario')
ax = axs[1]
ax.bar(range(len(PIC)), PIC.pct_varianza, color=[AZ, INK, '#8cab70', ACC])
for i, v_ in enumerate(PIC.pct_varianza): ax.text(i, v_ + .15, f'{v_:.1f} %', ha='center')
ax.set_xticks(range(len(PIC)), [n.split(' (')[0] for n in PIC.ciclo]); ax.set_ylabel('% de la varianza horaria')
ax.set_title('Varianza que explica cada ciclo por sí solo')
fig.tight_layout(); guardar(fig, 'S2_espectro_lomb_scargle.png')

# S3: tiempo-frecuencia
fig, axs = plt.subplots(2, 1, figsize=(13, 6.2), gridspec_kw={'height_ratios': [1.6, 1]}, sharex=True)
ax = axs[0]
X = mdates.date2num(pd.to_datetime(cent)); Z = np.ma.masked_invalid(TF)
cmap = plt.get_cmap('magma_r').copy(); cmap.set_bad(GRIS)
pc = ax.pcolormesh(X, P_TF / 24, Z, cmap=cmap, shading='nearest', vmin=0, vmax=np.nanpercentile(TF, 99))
ax.set_yscale('log'); ax.set_yticks([.5, 1, 2, 5, 10], ['12 h', '1 día', '2 días', '5 días', '10 días']); ax.set_ylabel('Periodo')
ax.axhline(1, color='white', lw=.6, ls=':'); ax.axhline(.5, color='white', lw=.6, ls=':')
cb = fig.colorbar(pc, ax=ax, pad=.01); cb.set_label('Potencia')
ax.set_title('Espectrograma: periodograma por ventanas de 30 días (gris = ventana con < 75 % de horas)')
ax = axs[1]
ax.plot(X, FUERZA.potencia_12h, color=AZ, lw=1.2, marker='o', ms=2.5, label='Ciclo de 12 h (dos picos al día)')
ax.plot(X, FUERZA.potencia_24h, color=INK, lw=1.2, marker='o', ms=2.5, label='Ciclo de 24 h')
ax.legend(frameon=False, fontsize=8, loc='upper left'); ax.set_ylabel('Potencia'); ax.xaxis_date(); ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.set_title('Fuerza de los ciclos de 12 y 24 h en cada ventana de 30 días')
fig.tight_layout(); guardar(fig, 'S3_tiempo_frecuencia.png')

# S4: filtros
fig = plt.figure(figsize=(13, 7.2)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.25])
ax = fig.add_subplot(gs[0, 0])
ax.semilogx(1 / wf[1:] / 24, 20 * np.log10(abs(hf_lp[1:]) + 1e-12), color=INK, lw=2, label='Pasa-bajas (> 48 h)')
ax.semilogx(1 / wf[1:] / 24, 20 * np.log10(abs(hf_bp[1:]) + 1e-12), color=ACC, lw=2, label='Pasa-banda (10–30 h)')
ax.set_ylim(-60, 5); ax.set_xlim(1 / 12, 30); ax.set_xlabel('Periodo (días)'); ax.set_ylabel('Ganancia (dB)'); ax.legend(frameon=False, fontsize=7.5)
ax.set_title('Respuesta en frecuencia de los filtros Butterworth')
ax = fig.add_subplot(gs[0, 1:])
meses = range(1, 13); ax.bar(meses, amp_mes.reindex(meses), color=[ACC if m in (11, 12, 1, 2, 3, 4, 5) else AZ for m in meses])
ax.set_xticks(meses, MES); ax.set_ylabel('Amplitud del ciclo diario (µg/m³)'); ax.set_title('Amplitud del ciclo diario filtrado, por mes (todos los tramos continuos)')
ax = fig.add_subplot(gs[1, :])
z = FIL['2017-09-20':'2017-11-20']
ax.plot(z.index, z.PM10, color='#b9c0bb', lw=.8, label='PM₁₀ horario observado')
ax.plot(z.index, z.componente_lenta, color=INK, lw=2, label='Componente lenta (pasa-bajas)')
ax.plot(z.index, z.componente_lenta + z.ciclo_diario, color=ACC, lw=1, label='Lenta + ciclo diario (pasa-banda)')
ax.set_ylabel('PM₁₀ (µg/m³)'); ax.legend(frameon=False, ncol=3, fontsize=8, loc='upper left'); ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax.set_title('Descomposición con filtros: 20 de septiembre a 20 de noviembre de 2017 (transición de lluvias a secas)')
fig.tight_layout(); guardar(fig, 'S4_filtros.png')

# espectro reducido para el tablero (400 periodos)
idx = np.unique(np.linspace(0, len(periodos) - 1, 400).astype(int))
pd.DataFrame({'periodo_h': periodos[idx].round(2), 'potencia': pot[idx]}).to_csv(PROC / 'senales_espectro.csv', index=False)
CIF = dict(remuestreo=REM.to_dict('records'), picos=PIC.round(4).to_dict('records'), fondo=float(ref),
           var_lenta=float(var_lenta), var_diaria=float(var_diaria), horas_filtradas=int(usados),
           amplitud_diaria_mes={int(k): round(float(v_), 1) for k, v_ in amp_mes.items()},
           potencia24_mes={int(k): (None if pd.isna(v_) else round(float(v_), 3)) for k, v_ in f24_mes.items()},
           potencia12_mes={int(k): (None if pd.isna(v_) else round(float(v_), 3)) for k, v_ in f12_mes.items()},
           ventanas_validas=int(np.isfinite(TF[i24]).sum()), ventanas_totales=len(inicios))
(PROC / 'cifras_senales.json').write_text(json.dumps(CIF, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
print(json.dumps({k: CIF[k] for k in ('var_lenta', 'var_diaria', 'horas_filtradas', 'amplitud_diaria_mes', 'potencia24_mes', 'potencia12_mes', 'ventanas_validas', 'ventanas_totales')}, ensure_ascii=False))
print(REM.to_string())
