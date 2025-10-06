# /home/zlli/mddnet_human/model/pathway_connection.py
import pandas as pd
import numpy as np
from data.gmt_reader import GMT

def load_pathway(pathway_file, h_pathway_file, entrez_gene_file, target_gene_list):
    """
    Loads pathway information and aligns it to a target list of genes.
    """
    gmt = GMT()
    pathway_df = gmt.load_data(pathway_file, 1)
    pathway_df['value'] = 1
    
    pathway_gene_mask = pd.pivot_table(
        pathway_df, 
        values='value', 
        index='gene', 
        columns='group', 
        aggfunc=np.sum
    ).fillna(0)
    
    # --- THE CRITICAL ALIGNMENT STEP ---
    # Re-index the pathway mask to match the target gene list from our data.
    # This adds missing genes (with all-zero pathway membership) and removes
    # pathway genes that are not in our expression data. It also ensures the order is identical.
    pathway_gene_mask = pathway_gene_mask.reindex(target_gene_list).fillna(0)
    
    gene_symbols = pathway_gene_mask.index.tolist()
    pathway_names = pathway_gene_mask.columns.tolist()
    pathway_gene_mask = pathway_gene_mask.T.to_numpy() # Shape: (n_pathways, n_genes)

    pathway_com = None 
    entrez_ids = None

    return pathway_com, pathway_names, entrez_ids, gene_symbols, pathway_gene_mask
