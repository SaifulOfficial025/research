import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Number of tasks (X-axis)
tasks = [300, 400, 500, 600, 700, 800, 900, 1000]

# 1. Normalized Average Latency
latency_maple = [0.48, 0.52, 0.56, 0.60, 0.63, 0.65, 0.67, 0.68]
latency_no_mha = [0.55, 0.59, 0.63, 0.68, 0.72, 0.75, 0.78, 0.80]
latency_no_collab = [0.60, 0.66, 0.72, 0.78, 0.84, 0.88, 0.92, 0.95]
latency_no_cer = [0.52, 0.56, 0.61, 0.65, 0.69, 0.73, 0.76, 0.79]

# 2. Reported Direct Carbon Emission (x10^6 MTon)
emission_maple = [0.48, 0.55, 0.65, 0.76, 0.85, 0.92, 0.97, 1.00]
emission_no_mha = [0.58, 0.68, 0.82, 0.95, 1.08, 1.18, 1.25, 1.30]
emission_no_collab = [0.62, 0.75, 0.90, 1.05, 1.20, 1.32, 1.42, 1.50]
emission_no_cer = [0.65, 0.80, 1.00, 1.18, 1.35, 1.50, 1.62, 1.70]

# 3. Task Execution Accuracy
accuracy_maple = [0.985, 0.982, 0.980, 0.978, 0.975, 0.972, 0.968, 0.965]
accuracy_no_mha = [0.980, 0.975, 0.968, 0.962, 0.955, 0.950, 0.947, 0.945]
accuracy_no_collab = [0.975, 0.968, 0.960, 0.952, 0.945, 0.938, 0.930, 0.925]
accuracy_no_cer = [0.982, 0.978, 0.972, 0.965, 0.958, 0.952, 0.948, 0.940]

# Create DataFrame
data = {
    'Number_of_Tasks': tasks,
    'MAPLE_Latency': latency_maple,
    'No_MHA_Latency': latency_no_mha,
    'No_Collab_Latency': latency_no_collab,
    'No_CER_Latency': latency_no_cer,
    
    'MAPLE_Emission': emission_maple,
    'No_MHA_Emission': emission_no_mha,
    'No_Collab_Emission': emission_no_collab,
    'No_CER_Emission': emission_no_cer,
    
    'MAPLE_Accuracy': accuracy_maple,
    'No_MHA_Accuracy': accuracy_no_mha,
    'No_Collab_Accuracy': accuracy_no_collab,
    'No_CER_Accuracy': accuracy_no_cer
}

df = pd.DataFrame(data)
df.to_csv('d:/Rimon/Research/extended_ablation_analysis.csv', index=False)

# Plotting
plt.rcParams.update({'font.size': 12})
markers = ['s', '^', 'o', 'd']
colors = ['blue', 'red', 'green', 'purple']
labels = [
    'MAPLE (MHA+MAPPO)', 
    'MAPLE (without MHA)', 
    'MAPLE (without Edge Collab)', 
    'MAPLE (without CER Forecast)'
]

fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))

# 1. Latency
axes[0].plot(df['Number_of_Tasks'], df['MAPLE_Latency'], marker=markers[0], color=colors[0], label=labels[0], linewidth=2)
axes[0].plot(df['Number_of_Tasks'], df['No_MHA_Latency'], marker=markers[1], color=colors[1], label=labels[1], linestyle='--')
axes[0].plot(df['Number_of_Tasks'], df['No_Collab_Latency'], marker=markers[2], color=colors[2], label=labels[2], linestyle='-.')
axes[0].plot(df['Number_of_Tasks'], df['No_CER_Latency'], marker=markers[3], color=colors[3], label=labels[3], linestyle=':')
axes[0].set_xlabel('Number of Tasks')
axes[0].set_ylabel('Normalized Average Latency')
axes[0].set_title('(a) Normalized average latency')
axes[0].legend()
axes[0].grid(True, linestyle='--', alpha=0.6)

# 2. Emission
axes[1].plot(df['Number_of_Tasks'], df['MAPLE_Emission'], marker=markers[0], color=colors[0], label=labels[0], linewidth=2)
axes[1].plot(df['Number_of_Tasks'], df['No_MHA_Emission'], marker=markers[1], color=colors[1], label=labels[1], linestyle='--')
axes[1].plot(df['Number_of_Tasks'], df['No_Collab_Emission'], marker=markers[2], color=colors[2], label=labels[2], linestyle='-.')
axes[1].plot(df['Number_of_Tasks'], df['No_CER_Emission'], marker=markers[3], color=colors[3], label=labels[3], linestyle=':')
axes[1].set_xlabel('Number of Tasks')
axes[1].set_ylabel('Reported Direct Carbon Emission\n($\\times 10^6$ MTon)')
axes[1].set_title('(b) Reported direct carbon emission')
axes[1].legend()
axes[1].grid(True, linestyle='--', alpha=0.6)

# 3. Accuracy
axes[2].plot(df['Number_of_Tasks'], df['MAPLE_Accuracy'], marker=markers[0], color=colors[0], label=labels[0], linewidth=2)
axes[2].plot(df['Number_of_Tasks'], df['No_MHA_Accuracy'], marker=markers[1], color=colors[1], label=labels[1], linestyle='--')
axes[2].plot(df['Number_of_Tasks'], df['No_Collab_Accuracy'], marker=markers[2], color=colors[2], label=labels[2], linestyle='-.')
axes[2].plot(df['Number_of_Tasks'], df['No_CER_Accuracy'], marker=markers[3], color=colors[3], label=labels[3], linestyle=':')
axes[2].set_xlabel('Number of Tasks')
axes[2].set_ylabel('Accuracy')
axes[2].set_title('(c) Task execution accuracy')
axes[2].legend()
axes[2].grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig('d:/Rimon/Research/extended_ablation_analysis.png', dpi=300, bbox_inches='tight')
