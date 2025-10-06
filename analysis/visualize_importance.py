import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def visualize_top_features():
    results_dir = '/home/zlli/mddnet_human/_logs/MDD_final_model/interpretation_results'
    
    # --- Load Data ---
    gene_df = pd.read_csv(os.path.join(results_dir, 'gene_importance.csv'))
    
    # --- Plot Top 20 Genes ---
    plt.figure(figsize=(10, 8))
    sns.barplot(x='importance', y='gene', data=gene_df.head(20), palette='viridis')
    plt.title('Top 20 Most Important Genes for MDD Classification')
    plt.xlabel('Total Importance Score')
    plt.ylabel('Gene')
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'top_20_genes.png'))
    print(f"Saved top 20 genes plot to {results_dir}")

if __name__ == '__main__':
    visualize_top_features()
