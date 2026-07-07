import pandas as pd
import numpy as np
import json
import joblib
import os
import time
import glob

MODELO_PATH = r"C:\DatosXAUUSD\Modelo\mejor_modelo.pkl"


# Buscar automáticamente la carpeta Files de MQL4
usuarios = os.path.expanduser("~")
posibles = glob.glob(usuarios + r"\AppData\Roaming\MetaQuotes\Terminal\*\MQL4\Files")

FILES_PATH = posibles[0] if posibles else r"C:\DatosXAUUSD"
RESULTADO_JSON = os.path.join(FILES_PATH, "prediccion.json")

print(f"Carpeta MQL4 Files: {FILES_PATH}")
print("Cargando modelo...")
modelo = joblib.load(MODELO_PATH)
features_names = modelo.get_booster().feature_names
print(f"✅ Modelo cargado: {len(features_names)} features")
print(f"📡 Esperando features_actual.csv...")

while True:
    archivo_csv = os.path.join(FILES_PATH, "features_actual.csv")
    
    if os.path.exists(archivo_csv):
        try:
            df = pd.read_csv(archivo_csv)
            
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
            
            print(f"✅ Predicción: {resultado['prediccion']} ({resultado['confianza']:.1%})")
            os.remove(archivo_csv)
            
        except Exception as e:
            print(f"❌ Error: {e}")
            if os.path.exists(archivo_csv):
                os.remove(archivo_csv)
    
    time.sleep(1)
