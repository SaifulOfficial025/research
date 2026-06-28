import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

datasets = [
    {
        "company": "GlobalFoundries",
        "orig": "GLOBAL Original.xlsx",
        "synth": "GlobalFoundries_synthetic_data_fixed.csv"
    },
    {
        "company": "INTEL",
        "orig": "INTEL Original.xlsx",
        "synth": "INTEL CORPORATION - Ocotillo Campus - synthetic_emissions_data_fixed.csv"
    },
    {
        "company": "NXP",
        "orig": "NXP Original.xlsx",
        "synth": "NXP synthetic_emissions_data (3).csv"
    }
]

print("=" * 80)
print("STATISTICAL SIGNIFICANCE TEST: ORIGINAL VS SYNTHETIC DATA FOR THREE COMPANIES")
print("=" * 80)

for ds in datasets:
    print(f"\nEvaluating Company: {ds['company']}")
    print("-" * 80)
    
    # Load data
    df_orig = pd.read_excel(ds['orig'])
    df_synth = pd.read_csv(ds['synth'])
    
    # Standardize column names (strip trailing/leading spaces)
    df_orig.columns = df_orig.columns.str.strip()
    df_synth.columns = df_synth.columns.str.strip()
    
    # Find intersecting numeric columns
    numeric_orig = df_orig.select_dtypes(include=[np.number]).columns.tolist()
    numeric_synth = df_synth.select_dtypes(include=[np.number]).columns.tolist()
    
    # Ignore identifying features like 'Year' or 'Facility Id'
    ignore_cols = ['Year', 'Facility Id']
    
    features = [c for c in numeric_orig if c in numeric_synth and c not in ignore_cols]
    
    for feat in features:
        data_orig = df_orig[feat].dropna().values
        data_synth = df_synth[feat].dropna().values
        
        # Skip features with no variation or less than 2 samples
        if len(data_orig) < 2 or len(data_synth) < 2 or np.all(data_orig == data_orig[0]) or np.all(data_synth == data_synth[0]):
            continue
            
        # Descriptive stats
        mean_orig, std_orig = np.mean(data_orig), np.std(data_orig)
        mean_synth, std_synth = np.mean(data_synth), np.std(data_synth)
        
        # Welch's T-Test for Mean Difference
        t_stat, p_val_t = stats.ttest_ind(data_orig, data_synth, equal_var=False)
        
        # Levene's Test for Variance/Std Dev Difference
        try:
            w_stat, p_val_lev = stats.levene(data_orig, data_synth)
        except Exception:
            p_val_lev = np.nan
        
        # Formatting
        mean_sig = "Significant Diff (Bad)" if p_val_t < 0.05 else "No Significant Diff (Good)"
        std_sig = "Significant Diff (Bad)" if pd.isna(p_val_lev) or p_val_lev < 0.05 else "No Significant Diff (Good)"
        
        print(f"Feature: {feat}")
        print(f"  --> MEAN COMPARISON: p-value = {p_val_t:.4f} ({mean_sig}) | Orig: {mean_orig:.2f}, Synth: {mean_synth:.2f}")
        if not pd.isna(p_val_lev):
            print(f"  --> STD  COMPARISON: p-value = {p_val_lev:.4f} ({std_sig}) | Orig: {std_orig:.2f}, Synth: {std_synth:.2f}")
        else:
            print(f"  --> STD  COMPARISON: Skipped due to lack of variance in samples")
    print("=" * 80)
