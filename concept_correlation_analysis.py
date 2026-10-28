
import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[0]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_concept_cascades():
    csv_path = str(CODE_ROOT / 'inference_results_combined' / 'inference_patient_predictions.csv')
    save_dir = str(CODE_ROOT / 'interpretability_vis' / 'Concept_Error_Cascades')
    os.makedirs(save_dir, exist_ok=True)
    
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}. Please run your inference script first.")
        return

    df = pd.read_csv(csv_path)
    concepts = [
        ("Internal Echo", "Internal_Echo"),
        ("Morphology", "Morphology"),
        ("Boundary", "Boundary"),
        ("Solid Component", "Solid"),
        ("Septation", "Separation"),
        ("Papillary Projection", "Nipple"),
        ("Blood Flow Signal", "Blood_Flow"),
    ]
    required = {"Mal_GT", "Mal_Pred"}
    for _, column in concepts:
        required.update((f"{column}_GT", f"{column}_Pred"))
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    
    df['Mal_Error'] = df['Mal_GT'] != df['Mal_Pred']
    total_mal_errors = df['Mal_Error'].sum()
    
    if total_mal_errors == 0:
        print("Amazing! Your model made 0 diagnostic errors. Correlation analysis is empty.")
        return

    correlation_data = []
    
    for display_name, column in concepts:
        concept_error = df[f'{column}_GT'] != df[f'{column}_Pred']
        co_occurrence = int((df['Mal_Error'] & concept_error).sum())
        prob_error = (co_occurrence / total_mal_errors) * 100
        
        correlation_data.append({
            "Clinical Concept": display_name,
            "Co-occurrence Count": co_occurrence,
            "Malignancy Error Count": int(total_mal_errors),
            "Co-occurrence Probability (%)": prob_error
        })
        
    df_corr = pd.DataFrame(correlation_data)
    df_corr = df_corr.sort_values(by="Co-occurrence Probability (%)", ascending=False)
    df_corr.to_csv(os.path.join(save_dir, "concept_error_cascade.csv"), index=False)
    
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"]
    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["mathtext.fontset"] = "stix"
    
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")
    
    ax = sns.barplot(
        x="Co-occurrence Probability (%)", 
        y="Clinical Concept", 
        data=df_corr, 
        palette="Reds_r" 
    )
    
    for p in ax.patches:
        width = p.get_width()
        plt.text(width + 1.0, p.get_y() + p.get_height()/2. + 0.1, f'{width:.1f}%', 
                 ha="left", fontsize=11, fontfamily="serif", fontweight="bold")

    plt.title(f"Concept errors among malignancy errors (n={total_mal_errors})", 
              fontsize=15, fontweight='bold', pad=15, fontfamily="serif")
    plt.xlabel("Concept errors among malignancy errors (%)", fontsize=14, fontfamily="serif", fontweight="bold")
    plt.ylabel("Clinical Concepts (Nodes in GCN)", fontsize=14, fontfamily="serif", fontweight="bold")
    plt.xlim(0, max(df_corr["Co-occurrence Probability (%)"]) + 15)
    
    ax.set_yticklabels(ax.get_yticklabels(), fontfamily="serif", fontweight="bold")
    ax.set_xticklabels(ax.get_xticklabels(), fontfamily="serif", fontweight="bold")
    
    plt.tight_layout()
    plot_path = os.path.join(save_dir, "concept_error_cascade.pdf")
    plt.savefig(plot_path, format='pdf', dpi=300)
    plt.savefig(plot_path.replace('.pdf', '.png'), format='png', dpi=300)
    print(f"Cascade analysis plot saved to {plot_path}")

if __name__ == "__main__":
    analyze_concept_cascades()
