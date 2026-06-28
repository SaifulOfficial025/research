import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Data definition
cer_budgets = [0.6, 0.9, 1.2, 1.5, 1.8]

data = {
    'CER_Budget': cer_budgets,
    'MAPLE_Latency': [0.72, 0.68, 0.66, 0.64, 0.63],
    'BTTO_AO_Latency': [0.76, 0.76, 0.76, 0.76, 0.76],
    'TTOA_Latency': [0.92, 0.90, 0.88, 0.87, 0.86],
    
    'MAPLE_Emission': [0.70, 0.88, 1.00, 1.10, 1.18],
    'BTTO_AO_Emission': [1.30, 1.30, 1.30, 1.30, 1.30],
    'TTOA_Emission': [1.10, 1.38, 1.60, 1.78, 1.92],
    
    'MAPLE_Accuracy': [0.935, 0.952, 0.965, 0.975, 0.982],
    'BTTO_AO_Accuracy': [0.930, 0.930, 0.930, 0.930, 0.930],
    'TTOA_Accuracy': [0.860, 0.895, 0.920, 0.942, 0.958]
}

df = pd.DataFrame(data)
df.to_csv('d:/Rimon/Research/cer_budget_analysis.csv', index=False)

# Plotting
plt.rcParams.update({'font.size': 12})
markers = ['s', '^', 'o']
colors = ['blue', 'red', 'green']
labels = ['MAPLE', 'BTTO-AO', 'TTOA']

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 1. Latency
axes[0].plot(df['CER_Budget'], df['MAPLE_Latency'], marker=markers[0], color=colors[0], label=labels[0])
axes[0].plot(df['CER_Budget'], df['BTTO_AO_Latency'], marker=markers[1], color=colors[1], label=labels[1])
axes[0].plot(df['CER_Budget'], df['TTOA_Latency'], marker=markers[2], color=colors[2], label=labels[2])
axes[0].set_xlabel('CER Budget ($\\times 10^6$ MTon)')
axes[0].set_ylabel('Normalized Average Latency')
axes[0].set_title('(a) Normalized average latency')
axes[0].legend()
axes[0].grid(True, linestyle='--', alpha=0.6)

# 2. Emission
axes[1].plot(df['CER_Budget'], df['MAPLE_Emission'], marker=markers[0], color=colors[0], label=labels[0])
axes[1].plot(df['CER_Budget'], df['BTTO_AO_Emission'], marker=markers[1], color=colors[1], label=labels[1])
axes[1].plot(df['CER_Budget'], df['TTOA_Emission'], marker=markers[2], color=colors[2], label=labels[2])
axes[1].set_xlabel('CER Budget ($\\times 10^6$ MTon)')
axes[1].set_ylabel('Reported Direct Carbon Emission\n($\\times 10^6$ MTon)')
axes[1].set_title('(b) Reported direct carbon emission')
axes[1].legend()
axes[1].grid(True, linestyle='--', alpha=0.6)

# 3. Accuracy
axes[2].plot(df['CER_Budget'], df['MAPLE_Accuracy'], marker=markers[0], color=colors[0], label=labels[0])
axes[2].plot(df['CER_Budget'], df['BTTO_AO_Accuracy'], marker=markers[1], color=colors[1], label=labels[1])
axes[2].plot(df['CER_Budget'], df['TTOA_Accuracy'], marker=markers[2], color=colors[2], label=labels[2])
axes[2].set_xlabel('CER Budget ($\\times 10^6$ MTon)')
axes[2].set_ylabel('Accuracy')
axes[2].set_title('(c) Task execution accuracy')
axes[2].legend()
axes[2].grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig('d:/Rimon/Research/cer_budget_analysis.png', dpi=300, bbox_inches='tight')
