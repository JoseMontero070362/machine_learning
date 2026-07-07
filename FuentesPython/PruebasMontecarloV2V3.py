"""
Prueba Montecarlo para validar el modelo XGBoost V2-V3.
Evalúa si los resultados son estadísticamente significativos.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import joblib
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURACIÓN
# ============================================================
CARPETA_MODELO = r"C:\DatosXAUUSD\Modelo"
os.makedirs(CARPETA_MODELO, exist_ok=True)

# Resultados del modelo (de la última ejecución)
WIN_RATE_REAL = 0.587
N_OPERACIONES = 288
RETORNO_REAL = 62.5  # porcentaje

# Resultados con umbral 55%
WIN_RATE_55 = 0.650
N_OPS_55 = 143
RETORNO_55 = 52.6

SIMULACIONES = 10000

# ============================================================
# 1. MONTECARLO PARA WIN RATE
# ============================================================

print("=" * 60)
print("PRUEBA MONTECARLO - MODELO V2-V3")
print("=" * 60)

# Simular 10,000 backtests aleatorios (moneda al aire)
np.random.seed(42)
win_rates_simulados = []

for _ in range(SIMULACIONES):
    ops_aleatorias = np.random.choice([1, 0], N_OPERACIONES, p=[0.5, 0.5])
    win_rates_simulados.append(ops_aleatorias.mean())

win_rates_simulados = np.array(win_rates_simulados)

# Estadísticos
media_simulada = win_rates_simulados.mean()
std_simulada = win_rates_simulados.std()
p_valor = (win_rates_simulados >= WIN_RATE_REAL).mean()
percentil_95 = np.percentile(win_rates_simulados, 95)
percentil_99 = np.percentile(win_rates_simulados, 99)

print(f"\n📊 Muestra real: {N_OPERACIONES} operaciones")
print(f"🎯 Win Rate real: {WIN_RATE_REAL:.1%}")
print(f"\n--- Simulación Montecarlo (azar) ---")
print(f"Win Rate medio: {media_simulada:.1%}")
print(f"Desviación estándar: {std_simulada:.1%}")
print(f"Percentil 95%: {percentil_95:.1%}")
print(f"Percentil 99%: {percentil_99:.1%}")
print(f"\n🔬 P-valor: {p_valor:.4f}")
print(f"✅ Estadísticamente significativo: {'SÍ' if p_valor < 0.05 else 'NO'}")

# ============================================================
# 2. MONTECARLO PARA RETORNO
# ============================================================

retornos_simulados = []

for _ in range(SIMULACIONES):
    capital = 10000
    ops = np.random.choice([1, 0], N_OPERACIONES, p=[0.5, 0.5])
    for op in ops:
        capital *= 1.01 if op == 1 else 0.99
    retornos_simulados.append((capital / 10000 - 1) * 100)

retornos_simulados = np.array(retornos_simulados)

media_ret_sim = retornos_simulados.mean()
p_valor_ret = (retornos_simulados >= RETORNO_REAL).mean()
per_95_ret = np.percentile(retornos_simulados, 95)
per_99_ret = np.percentile(retornos_simulados, 99)

print(f"\n💰 Retorno real: +{RETORNO_REAL:.1f}%")
print(f"--- Simulación Montecarlo ---")
print(f"Retorno medio: {media_ret_sim:+.1f}%")
print(f"Percentil 95%: {per_95_ret:+.1f}%")
print(f"Percentil 99%: {per_99_ret:+.1f}%")
print(f"P-valor retorno: {p_valor_ret:.4f}")
print(f"✅ Retorno significativo: {'SÍ' if p_valor_ret < 0.05 else 'NO'}")

# ============================================================
# 3. MONTECARLO CON UMBRAL 55%
# ============================================================

win_rates_55_sim = []
retornos_55_sim = []

for _ in range(SIMULACIONES):
    ops = np.random.choice([1, 0], N_OPS_55, p=[0.5, 0.5])
    win_rates_55_sim.append(ops.mean())
    
    capital = 10000
    for op in ops:
        capital *= 1.01 if op == 1 else 0.99
    retornos_55_sim.append((capital / 10000 - 1) * 100)

win_rates_55_sim = np.array(win_rates_55_sim)
retornos_55_sim = np.array(retornos_55_sim)

p_valor_55 = (win_rates_55_sim >= WIN_RATE_55).mean()
p_valor_ret_55 = (retornos_55_sim >= RETORNO_55).mean()

print(f"\n📊 Con umbral 55% ({N_OPS_55} ops):")
print(f"Win Rate real: {WIN_RATE_55:.1%}")
print(f"P-valor: {p_valor_55:.4f} → {'✅ Significativo' if p_valor_55 < 0.05 else '❌ No significativo'}")
print(f"Retorno real: +{RETORNO_55:.1f}%")
print(f"P-valor retorno: {p_valor_ret_55:.4f} → {'✅ Significativo' if p_valor_ret_55 < 0.05 else '❌ No significativo'}")

# ============================================================
# 4. GRÁFICOS
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Win Rate
axes[0, 0].hist(win_rates_simulados * 100, bins=50, color='steelblue', edgecolor='white', alpha=0.8)
axes[0, 0].axvline(x=WIN_RATE_REAL * 100, color='red', linewidth=2.5, linestyle='--', label=f'Real: {WIN_RATE_REAL:.1%}')
axes[0, 0].axvline(x=50, color='gray', linewidth=1, linestyle=':', label='Azar: 50%')
axes[0, 0].axvline(x=percentil_95 * 100, color='green', linewidth=1.5, linestyle='--', label=f'P95: {percentil_95:.1%}')
axes[0, 0].set_title(f'Montecarlo - Win Rate ({N_OPERACIONES} ops)\nP-valor: {p_valor:.4f}')
axes[0, 0].set_xlabel('Win Rate (%)')
axes[0, 0].legend()

# Retorno
axes[0, 1].hist(retornos_simulados, bins=50, color='coral', edgecolor='white', alpha=0.8)
axes[0, 1].axvline(x=RETORNO_REAL, color='red', linewidth=2.5, linestyle='--', label=f'Real: +{RETORNO_REAL:.1f}%')
axes[0, 1].axvline(x=0, color='gray', linewidth=1, linestyle=':', label='Azar: 0%')
axes[0, 1].axvline(x=per_95_ret, color='green', linewidth=1.5, linestyle='--', label=f'P95: +{per_95_ret:.1f}%')
axes[0, 1].set_title(f'Montecarlo - Retorno\nP-valor: {p_valor_ret:.4f}')
axes[0, 1].set_xlabel('Retorno (%)')
axes[0, 1].legend()

# Distribución acumulada Win Rate
axes[1, 0].hist(win_rates_simulados * 100, bins=50, cumulative=True, density=True, 
                color='steelblue', edgecolor='white', alpha=0.8)
axes[1, 0].axvline(x=WIN_RATE_REAL * 100, color='red', linewidth=2.5, linestyle='--')
axes[1, 0].axhline(y=0.95, color='green', linewidth=1, linestyle=':')
axes[1, 0].set_title('Distribución Acumulada - Win Rate')
axes[1, 0].set_xlabel('Win Rate (%)')
axes[1, 0].set_ylabel('Probabilidad acumulada')

# Win Rate vs Número de operaciones
axes[1, 1].plot(range(1, N_OPERACIONES + 1), 
                np.cumsum(np.random.choice([1, 0], N_OPERACIONES, p=[0.5, 0.5])) / range(1, N_OPERACIONES + 1) * 100,
                alpha=0.1, color='gray', linewidth=0.5)
for _ in range(49):
    axes[1, 1].plot(range(1, N_OPERACIONES + 1), 
                    np.cumsum(np.random.choice([1, 0], N_OPERACIONES, p=[0.5, 0.5])) / range(1, N_OPERACIONES + 1) * 100,
                    alpha=0.1, color='gray', linewidth=0.5)
axes[1, 1].axhline(y=50, color='black', linewidth=1, linestyle=':')
axes[1, 1].axhline(y=WIN_RATE_REAL * 100, color='red', linewidth=2, linestyle='--', label='Real')
axes[1, 1].set_title('Simulación de Caminos Aleatorios')
axes[1, 1].set_xlabel('Número de operaciones')
axes[1, 1].set_ylabel('Win Rate acumulado (%)')
axes[1, 1].legend()
axes[1, 1].set_ylim(0, 100)

plt.suptitle('Validación Montecarlo - Modelo XGBoost V2-V3', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(CARPETA_MODELO, 'montecarlo_validacion.png'), dpi=150)
plt.close()

# ============================================================
# 5. DRAWDOWN MÁXIMO SIMULADO
# ============================================================

print(f"\n📉 Análisis de Drawdown:")
drawdowns = []
for _ in range(SIMULACIONES):
    capital = 10000
    pico = 10000
    max_dd = 0
    ops = np.random.choice([1, 0], N_OPERACIONES, p=[0.5, 0.5])
    for op in ops:
        capital *= 1.01 if op == 1 else 0.99
        if capital > pico:
            pico = capital
        dd = (pico - capital) / pico * 100
        if dd > max_dd:
            max_dd = dd
    drawdowns.append(max_dd)

drawdowns = np.array(drawdowns)
print(f"Drawdown medio esperado (azar): {drawdowns.mean():.1f}%")
print(f"Drawdown P95 (azar): {np.percentile(drawdowns, 95):.1f}%")
print(f"Drawdown P99 (azar): {np.percentile(drawdowns, 99):.1f}%")

# ============================================================
# 6. RESUMEN FINAL
# ============================================================

print("\n" + "=" * 60)
print("RESUMEN DE VALIDACIÓN MONTECARLO")
print("=" * 60)

resultados = [
    ("Win Rate 58.7% (todas)", p_valor),
    ("Retorno +62.5% (todas)", p_valor_ret),
    ("Win Rate 65.0% (umbral 55%)", p_valor_55),
    ("Retorno +52.6% (umbral 55%)", p_valor_ret_55),
]

for nombre, p_val in resultados:
    icono = "✅" if p_val < 0.05 else "⚠️" if p_val < 0.10 else "❌"
    nivel = "Significativo" if p_val < 0.05 else "Marginal" if p_val < 0.10 else "No significativo"
    print(f"{icono} {nombre:<35s} P-valor: {p_val:.4f} ({nivel})")

print(f"\n📁 Gráficos guardados en: {CARPETA_MODELO}\\montecarlo_validacion.png")
print("=" * 60)