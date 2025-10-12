import pandas as pd
import plotly.graph_objects as go
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data.gmt_reader import GMT

def create_sankey():
    N_TOP_GENES = 25
    N_TOP_PATHWAYS = 20
    EXP_NAME = 'mdd_net_model_human'
    
    project_root = '/home/zlli/mddnet_human'
    results_dir = os.path.join(project_root, f'_logs/{EXP_NAME}/interpretation_results')
    pathway_file = os.path.join(project_root, 'data/pathways/MDD_Combined/all_pathways.gmt')

    print(f"Loading data from: {results_dir}")
    gene_importance_df = pd.read_csv(os.path.join(results_dir, 'gene_importance.csv'))
    
    gmt = GMT()
    pathway_df = gmt.load_data(pathway_file, 1)
    pathway_df['group_name'] = pathway_df['group'].str.split('\t').str[1].fillna(pathway_df['group'])

    top_genes = gene_importance_df.head(N_TOP_GENES)
    print(f"Found {len(top_genes)} top genes.")
    
    gene_pathway_links = pathway_df[pathway_df['gene'].isin(top_genes['gene'])]
    print(f"Found {len(gene_pathway_links)} pathway links for the top genes.")

    if gene_pathway_links.empty:
        print("\nERROR: No pathway annotations found for top genes. Cannot generate Sankey diagram.")
        return

    top_pathways = gene_pathway_links['group_name'].value_counts().nlargest(N_TOP_PATHWAYS).index.tolist()
    sankey_df = gene_pathway_links[gene_pathway_links['group_name'].isin(top_pathways)]
    
    if sankey_df.empty:
        print("\nERROR: After filtering, no links remain. Cannot generate Sankey diagram.")
        return
        
    all_labels = pd.concat([sankey_df['gene'], sankey_df['group_name']]).unique().tolist()
    label_map = {label: i for i, label in enumerate(all_labels)}
    
    source = sankey_df['gene'].map(label_map).tolist()
    target = sankey_df['group_name'].map(label_map).tolist()
    value = [1] * len(sankey_df)

    fig = go.Figure(data=[go.Sankey(
        node=dict(pad=15, thickness=20, line=dict(color="black", width=0.5), label=all_labels),
        link=dict(source=source, target=target, value=value)
    )])

    fig.update_layout(title_text="Biological Hierarchy of Top Genes and Pathways in MDD-Net", font_size=10)
    
    output_path = os.path.join(results_dir, 'sankey_diagram.html')
    fig.write_html(output_path)
    print(f"Sankey diagram saved to: {output_path}")

if __name__ == '__main__':
    create_sankey()
