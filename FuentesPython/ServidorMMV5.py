import pandas as pd
import numpy as np
import json
import joblib
import os
import time
import glob

MODELO_PATH = r"C:\DatosXAUUSD\Modelo\modelo_mm_v5.pkl"

usuarios = os.path.expanduser("~")
posibles = glob.glob(usuarios + r"\AppData\Roaming\MetaQuotes\Terminal\*\MQL4\Files")
FILES_PATH = posibles[0] if posibles else r"C:\DatosXAUUSD"

FEATURES_CSV = os.path.join(FILES_PATH, "features_mm_v5.csv")
RESULTADO_JSON = os.path.join(FILES_PATH, "prediccion_mm_v5.json")

print(f"Carpeta MQL4 Files: {FILES_PATH}")
print("Cargando modelo MM V5...")
modelo = joblib.load(MODELO_PATH)
features_names = modelo.get_booster().feature_names
print(f"✅ Modelo MM V5 cargado: {len(features_names)} features")
print(f"📡 Esperando {FEATURES_CSV}...")

while True:
    if os.path.exists(FEATURES_CSV):
        try:
            df = pd.read_csv(FEATURES_CSV)
            features = []
            for nombre in features_names:
                if nombre in df.columns:
                    features.append(float(df[nombre].iloc[0]))
                else:
                    features.append(0.0)
            X = np.array([features])
            prob = modelo.predict_proba(X)[0]
            pred = int(modelo.predict(X)[0])
            resultado = {
                'prediccion': 'Alcista' if pred == 0 else 'Bajista',
                'prob_alcista': float(prob[0]),
                'prob_bajista': float(prob[1]),
                'confianza': float(max(prob)),
                'status': 'ok'
            }
            with open(RESULTADO_JSON, 'w') as f:
                json.dump(resultado, f)
            print(f"✅ MM V5: {resultado['prediccion']} ({resultado['confianza']:.1%})")
            os.remove(FEATURES_CSV)
        except Exception as e:
            print(f"❌ Error: {e}")
            if os.path.exists(FEATURES_CSV): os.remove(FEATURES_CSV)
    time.sleep(1)