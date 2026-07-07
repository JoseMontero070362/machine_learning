"""
Prueba Montecarlo para modelo MM20/MM200 + CRT Reversión H1.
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

# Resultados del modelo MM
WIN_RATE_REAL = 0.612
N_OPERACIONES = 291
RETORNO_REAL = 88.8

# Con umbral 55%
WIN_RATE_55 = 0.638
N_OPS_55 = 207
RETORNO_55 = 75.0

# Con umbral 60%
WIN_RATE_60 = 0.675
N_OPS_60 = 126
RETORNO_60 = 54.3

SIMULACIONES = 10000

# ============================================================
# 1. MONTECARLO WIN RATE
# ============================================================

print("=" * 60)
print("PRUEBA MONTECARLO - MODELO MM + CRT REVERSIÓN H1")
print("=" * 60)

np.random.seed(42)
win_rates_simulados = []
for _ in range(SIMULACIONES):
    ops_aleatorias = np.random.choice([1, 0], N_OPERACIONES, p=[0.5, 0.5])
    win_rates_simulados.append(ops_aleatorias.mean())
win_rates_simulados = np.array(win_rates_simulados)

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
# 2. MONTECARLO RETORNO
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

print(f"\n💰 Retorno real: +{RETORNO_REAL:.1f}%")
print(f"--- Simulación Montecarlo ---")
print(f"Retorno medio: {media_ret_sim:+.1f}%")
print(f"P-valor retorno: {p_valor_ret:.4f}")
print(f"✅ Retorno significativo: {'SÍ' if p_valor_ret < 0.05 else 'NO'}")

# ============================================================
# 3. MONTECARLO CON UMBRALES
# ============================================================

print(f"\n--- Con umbral 55% ({N_OPS_55} ops) ---")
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

print(f"Win Rate {WIN_RATE_55:.1%}: P-valor {p_valor_55:.4f} → {'✅' if p_valor_55<0.05 else '❌'}")
print(f"Retorno +{RETORNO_55:.1f}%: P-valor {p_valor_ret_55:.4f} → {'✅' if p_valor_ret_55<0.05 else '❌'}")

print(f"\n--- Con umbral 60% ({N_OPS_60} ops) ---")
win_rates_60_sim = []
retornos_60_sim = []
for _ in range(SIMULACIONES):
    ops = np.random.choice([1, 0], N_OPS_60, p=[0.5, 0.5])
    win_rates_60_sim.append(ops.mean())
    capital = 10000
    for op in ops:
        capital *= 1.01 if op == 1 else 0.99
    retornos_60_sim.append((capital / 10000 - 1) * 100)

win_rates_60_sim = np.array(win_rates_60_sim)
retornos_60_sim = np.array(retornos_60_sim)
p_valor_60 = (win_rates_60_sim >= WIN_RATE_60).mean()
p_valor_ret_60 = (retornos_60_sim >= RETORNO_60).mean()

print(f"Win Rate {WIN_RATE_60:.1%}: P-valor {p_valor_60:.4f} → {'✅' if p_valor_60<0.05 else '❌'}")
print(f"Retorno +{RETORNO_60:.1f}%: P-valor {p_valor_ret_60:.4f} → {'✅' if p_valor_ret_60<0.05 else '❌'}")

# ============================================================
# 4. COMPARACIÓN CON MODELO ORIGINAL
# ============================================================

print(f"\n{'='*60}")
print("COMPARACIÓN MONTE CARLO: ORIGINAL vs MM")
print(f"{'='*60}")

# Datos del modelo original
p_valor_original = 0.0012
p_valor_ret_original = 0.0023

print(f"\n{'Modelo':<20s} {'Win Rate':<12s} {'P-valor':<12s} {'Retorno':<12s} {'P-valor Ret':<12s}")
print("-" * 70)
print(f"{'Original V2-V3':<20s} {'58.7%':<12s} {p_valor_original:<12.4f} {'+62.5%':<12s} {p_valor_ret_original:<12.4f}")
print(f"{'MM + CRT':<20s} {WIN_RATE_REAL:<12.1%} {p_valor:<12.4f} {f'+{RETORNO_REAL}%':<12s} {p_valor_ret:<12.4f}")

# ============================================================
# 5. GRÁFICOS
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
axes[0, 1].set_title(f'Montecarlo - Retorno\nP-valor: {p_valor_ret:.4f}')
axes[0, 1].set_xlabel('Retorno (%)')
axes[0, 1].legend()

# Comparación Win Rate
modelos = ['Original V2-V3', 'MM + CRT']
wrs = [58.7, WIN_RATE_REAL * 100]
pvals = [p_valor_original, p_valor]
colors = ['#2196F3', '#4CAF50']
axes[1, 0].bar(modelos, wrs, color=colors)
axes[1, 0].axhline(y=50, color='gray', linestyle=':')
for i, (wr, pv) in enumerate(zip(wrs, pvals)):
    axes[1, 0].text(i, wr + 0.5, f'{wr:.1f}%\nP={pv:.4f}', ha='center', fontsize=9)
axes[1, 0].set_title('Comparación Win Rate')
axes[1, 0].set_ylabel('Win Rate (%)')

# Comparación Retorno
rets = [62.5, RETORNO_REAL]
pvals_ret = [p_valor_ret_original, p_valor_ret]
axes[1, 1].bar(modelos, rets, color=colors)
axes[1, 1].axhline(y=0, color='gray', linestyle=':')
for i, (r, pv) in enumerate(zip(rets, pvals_ret)):
    axes[1, 1].text(i, r + 1, f'+{r:.1f}%\nP={pv:.4f}', ha='center', fontsize=9)
axes[1, 1].set_title('Comparación Retorno')
axes[1, 1].set_ylabel('Retorno (%)')

plt.suptitle('Validación Montecarlo - Modelo MM20/MM200 + CRT Reversión H1', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(CARPETA_MODELO, 'montecarlo_mm.png'), dpi=150)
plt.close()

# ============================================================
# 6. RESUMEN FINAL
# ============================================================

print(f"\n{'='*60}")
print("RESUMEN DE VALIDACIÓN")
print(f"{'='*60}")

resultados = [
    ("Win Rate 61.2% (todas)", p_valor),
    ("Retorno +88.8% (todas)", p_valor_ret),
    ("Win Rate 63.8% (umbral 55%)", p_valor_55),
    ("Retorno +75.0% (umbral 55%)", p_valor_ret_55),
    ("Win Rate 67.5% (umbral 60%)", p_valor_60),
    ("Retorno +54.3% (umbral 60%)", p_valor_ret_60),
]

for nombre, p_val in resultados:
    icono = "✅" if p_val < 0.05 else "⚠️" if p_val < 0.10 else "❌"
    nivel = "Significativo" if p_val < 0.05 else "Marginal" if p_val < 0.10 else "No significativo"
    print(f"{icono} {nombre:<35s} P-valor: {p_val:.4f} ({nivel})")

print(f"\n📁 Gráficos guardados en: {CARPETA_MODELO}\\montecarlo_mm.png")
print("=" * 60)