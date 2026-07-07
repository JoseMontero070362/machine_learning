"""
Entrenamiento XGBoost con MM20/MM200 + CRT Reversión H1.
Features adicionales de medias móviles en 4 temporalidades.
"""

import os
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, accuracy_score
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURACIÓN
# ============================================================
CARPETA_CSV = r"C:\DatosXAUUSD\CSV_MM"
CARPETA_MODELO = r"C:\DatosXAUUSD\Modelo"
os.makedirs(CARPETA_MODELO, exist_ok=True)

UMBRAL_RUIDO = 0.001
SIMBOLO = "XAUUSD.I"
VELAS_OBS = {'H4': 2, 'H1': 8, 'M15': 32, 'M5': 96}
PERIODO_MM20 = 20
PERIODO_MM200 = 200
VELAS_PENDIENTE = 5

# ============================================================
# FUNCIONES
# ============================================================

def calcular_mm(close_series, periodo):
    """Calcula Media Móvil Simple"""
    if len(close_series) < periodo:
        return None
    return close_series.iloc[-periodo:].mean()

def calcular_pendiente(close_series, velas):
    """Calcula pendiente de MM sobre últimas N velas"""
    if len(close_series) < velas + 1:
        return 0
    return (close_series.iloc[-1] - close_series.iloc[-velas]) / velas

def get_crt_reversion(v1High, v1Low, v1Close, v2High, v2Low, v2Close, v2Open):
    """CRT Reversión - Solo patrones de reversión"""
    rompeArriba = v2High > v1High
    rompeAbajo = v2Low < v1Low
    cierraDentro = v1Low < v2Close < v1High
    rompeAmbos = rompeArriba and rompeAbajo
    rompeSoloUno = (rompeArriba or rompeAbajo) and not rompeAmbos
    
    # Reversión Simple
    if rompeSoloUno and cierraDentro:
        if rompeArriba: return -1  # SELL
        if rompeAbajo:  return 1   # BUY
    
    # Reversión Doble
    if rompeAmbos and cierraDentro:
        puntoMedio = (v1High + v1Low) / 2
        if v2Open > puntoMedio and v2Close < puntoMedio: return 1   # BUY
        if v2Open < puntoMedio and v2Close > puntoMedio: return -1  # SELL
    
    return 0

def extraer_features(fecha_str):
    features = {}
    datos_tf = {}
    
    # Cargar todas las TF
    for tf in ['H4', 'H1', 'M15', 'M5']:
        ruta = os.path.join(CARPETA_CSV, tf, f"{SIMBOLO}_{tf}_{fecha_str}.csv")
        if not os.path.exists(ruta):
            return None
        try:
            df = pd.read_csv(ruta, index_col=0, parse_dates=True)
        except:
            return None
        
        n_obs = VELAS_OBS[tf]
        if len(df) < n_obs + 1:
            return None
        
        datos_tf[tf] = df
        df_obs = df.iloc[:n_obs]
        if len(df_obs) < 2:
            return None
        
        prefijo = tf
        
        # --- Features originales ---
        features[f'{prefijo}_retorno_total'] = (df_obs['Close'].iloc[-1] - df_obs['Open'].iloc[0]) / df_obs['Open'].iloc[0]
        rango_total = df_obs['High'].max() - df_obs['Low'].min()
        features[f'{prefijo}_volatilidad'] = rango_total / df_obs['Close'].mean() if df_obs['Close'].mean() > 0 else 0
        features[f'{prefijo}_pct_alcistas'] = (df_obs['Close'] >= df_obs['Open']).sum() / len(df_obs)
        features[f'{prefijo}_pos_cierre'] = (df_obs['Close'].iloc[-1] - df_obs['Low'].min()) / rango_total if rango_total > 0 else 0.5
        
        for i in range(1, min(4, len(df_obs)+1)):
            vela = df_obs.iloc[-i]
            features[f'{prefijo}_retorno_obs_{-i}'] = (vela['Close'] - vela['Open']) / vela['Open'] if vela['Open'] > 0 else 0
            features[f'{prefijo}_rango_obs_{-i}'] = (vela['High'] - vela['Low']) / vela['Open'] if vela['Open'] > 0 else 0
        
        if 'Volume' in df_obs.columns and df_obs['Volume'].mean() > 0:
            features[f'{prefijo}_vol_ultimo'] = df_obs['Volume'].iloc[-1] / df_obs['Volume'].mean()
        
        if len(df_obs) >= 4:
            mitad = len(df_obs) // 2
            r1 = (df_obs['Close'].iloc[mitad] - df_obs['Open'].iloc[0]) / df_obs['Open'].iloc[0]
            r2 = (df_obs['Close'].iloc[-1] - df_obs['Open'].iloc[mitad]) / df_obs['Open'].iloc[mitad]
            features[f'{prefijo}_aceleracion'] = r2 - r1
        
        sombras_sup, sombras_inf = [], []
        for _, row in df_obs.iterrows():
            ca = max(row['Open'], row['Close']); cb = min(row['Open'], row['Close'])
            if row['Open'] > 0:
                sombras_sup.append((row['High'] - ca) / row['Open'])
                sombras_inf.append((cb - row['Low']) / row['Open'])
        if sombras_sup:
            features[f'{prefijo}_sombra_sup_media'] = np.mean(sombras_sup)
            features[f'{prefijo}_sombra_inf_media'] = np.mean(sombras_inf)
    
    # --- 🆕 FEATURES DE MEDIAS MÓVILES (para cada TF) ---
    for tf in ['H4', 'H1', 'M15', 'M5']:
        df = datos_tf[tf]
        n_obs = VELAS_OBS[tf]
        df_obs = df.iloc[:n_obs]
        closes = df_obs['Close']
        
        # MM20
        mm20 = calcular_mm(closes, PERIODO_MM20)
        if mm20 is not None:
            last_close = closes.iloc[-1]
            features[f'{tf}_mm20'] = mm20
            features[f'{tf}_precio_vs_mm20'] = 1.0 if last_close > mm20 else -1.0
            features[f'{tf}_dist_mm20_pct'] = (last_close - mm20) / mm20
        
        # MM200
        mm200 = calcular_mm(closes, PERIODO_MM200)
        if mm200 is not None:
            last_close = closes.iloc[-1]
            features[f'{tf}_mm200'] = mm200
            features[f'{tf}_precio_vs_mm200'] = 1.0 if last_close > mm200 else -1.0
            features[f'{tf}_dist_mm200_pct'] = (last_close - mm200) / mm200
        
        # Relación MM20 vs MM200
        if mm20 is not None and mm200 is not None:
            features[f'{tf}_mm20_vs_mm200'] = 1.0 if mm20 > mm200 else -1.0
            features[f'{tf}_mm20_mm200_diff_pct'] = (mm20 - mm200) / mm200
        
        # Pendiente MM20
        if len(closes) >= PERIODO_MM20 + VELAS_PENDIENTE:
            pendiente = calcular_pendiente(closes, VELAS_PENDIENTE)
            features[f'{tf}_pendiente_mm20'] = pendiente
            features[f'{tf}_pendiente_mm20_signo'] = 1.0 if pendiente > 0 else -1.0
    
    # --- 🆕 CRT REVERSIÓN H1 ---
    df_h1 = datos_tf['H1']
    if len(df_h1) >= 4:
        v1High_h1  = df_h1.iloc[-3]['High']
        v1Low_h1   = df_h1.iloc[-3]['Low']
        v1Close_h1 = df_h1.iloc[-3]['Close']
        v2High_h1  = df_h1.iloc[-2]['High']
        v2Low_h1   = df_h1.iloc[-2]['Low']
        v2Close_h1 = df_h1.iloc[-2]['Close']
        v2Open_h1  = df_h1.iloc[-2]['Open']
        
        crt_h1 = get_crt_reversion(v1High_h1, v1Low_h1, v1Close_h1, 
                                    v2High_h1, v2Low_h1, v2Close_h1, v2Open_h1)
        features['CRT_H1_reversion'] = crt_h1
    
    return features

# ============================================================
# CARGAR DATOS
# ============================================================

print("=" * 60)
print("ENTRENANDO CON MM20/MM200 + CRT REVERSIÓN H1")
print("=" * 60)

fechas, etiquetas = [], []
excluidas = 0
for archivo in sorted(os.listdir(os.path.join(CARPETA_CSV, "H4"))):
    if not archivo.endswith('.csv'): continue
    try:
        df = pd.read_csv(os.path.join(CARPETA_CSV, "H4", archivo), index_col=0, parse_dates=True)
    except: continue
    if len(df) < 3: continue
    v4 = df.iloc[-1]
    retorno = (v4['Close'] - v4['Open']) / v4['Open']
    if abs(retorno) < UMBRAL_RUIDO: excluidas += 1; continue
    fecha_str = archivo.replace('.csv','').split('_')[-1]
    fechas.append(fecha_str)
    etiquetas.append(0 if retorno > 0 else 1)

X_list, y_list = [], []
for i, fecha in enumerate(fechas):
    feat = extraer_features(fecha)
    if feat is not None:
        X_list.append(feat); y_list.append(etiquetas[i])

X = pd.DataFrame(X_list)
y = np.array(y_list)

fechas_dt = pd.to_datetime(fechas[:len(X)])
idx = np.argsort(fechas_dt)
X, y = X.iloc[idx].reset_index(drop=True), y[idx]

print(f"Muestras: {len(X)} | Features: {len(X.columns)} | Excluidas: {excluidas}")
print(f"Alcista: {(y==0).sum()} | Bajista: {(y==1).sum()}")

# ============================================================
# WALK-FORWARD
# ============================================================

n_train = int(len(X) * 0.70)
X_train, y_train = X.iloc[:n_train], y[:n_train]
X_test, y_test = X.iloc[n_train:], y[n_train:]

print(f"Train: {len(X_train)} | Test: {len(X_test)}")

scale = (y_train==0).sum() / max((y_train==1).sum(), 1)
modelo = xgb.XGBClassifier(
    n_estimators=500, max_depth=3, learning_rate=0.01,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
    gamma=0.1, reg_alpha=0.5, reg_lambda=1.0,
    scale_pos_weight=scale, random_state=42,
    eval_metric='logloss', early_stopping_rounds=50
)
modelo.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=50)

y_pred = modelo.predict(X_test)
y_prob = modelo.predict_proba(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\n🎯 PRECISIÓN: {acc:.2%}")
print(classification_report(y_test, y_pred, target_names=['Alcista','Bajista'], zero_division=0))

for umbral in [0.50, 0.55, 0.60]:
    capital = 10000; ops = wins = 0
    for i in range(len(y_test)):
        pred = y_pred[i]; conf = y_prob[i][pred]
        if conf >= umbral:
            capital *= 1.01 if pred == y_test[i] else 0.99
            ops += 1
            if pred == y_test[i]: wins += 1
    if ops > 0:
        print(f"Umbral {umbral:.0%}: {ops:3d} ops | Win: {wins/ops:.1%} | Ret: {(capital/10000-1)*100:+.1f}%")

# Importancia
importancias = pd.DataFrame({'feature': X.columns, 'importancia': modelo.feature_importances_}).sort_values('importancia', ascending=False)
print("\nTop 15 features:")
for _, row in importancias.head(15).iterrows():
    print(f"  {row['feature']:<35s} {row['importancia']:.4f}")

# Mostrar features nuevos
nuevos = [c for c in X.columns if 'mm' in c.lower() or 'CRT' in c or 'pendiente' in c]
print("\n📊 Importancia de nuevos features MM/CRT:")
for f in nuevos:
    imp = importancias[importancias['feature']==f]['importancia'].values
    if len(imp) > 0:
        print(f"  {f:<35s} {imp[0]:.4f}")

joblib.dump(modelo, os.path.join(CARPETA_MODELO, 'modelo_mm.pkl'))
print(f"\n✅ modelo_mm.pkl guardado")