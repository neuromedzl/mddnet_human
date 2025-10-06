# /home/zlli/mddnet_human/model/builders/mdd_models.py
# SIMPLIFIED ARCHITECTURE TO COMBAT OVERFITTING

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout
from model.layers_custom import SparseTF as MaskedDense
from model import pathway_connection as pc
import numpy as np

def build_mdd_net(args, gene_list):
    """
    Builds a simplified MDD-Net model.
    The massive Dense gene_layer has been REMOVED.
    """
    pathway_com, pathway_names, entrez_ids, gene_symbols, pathway_gene_mask = \
        pc.load_pathway(args['pathway_file'], args['h_pathway_file'], args['entrez_gene_file'], target_gene_list=gene_list)

    n_genes = len(gene_symbols)
    n_pathways = len(pathway_names)

    input_shape = (n_genes,)
    x_input = Input(shape=input_shape, name='input_genes')
    
    # Input now flows directly into a dropout layer before the pathway layer.
    hidden_genes_dropout = Dropout(args.get('dropout', 0.5))(x_input)

    pathway_layer = MaskedDense(
        n_pathways,
        map=pathway_gene_mask.T,
        use_bias=True,
        activation='tanh',
        name='pathway_layer'
    )
    
    hidden_pathways = pathway_layer(hidden_genes_dropout)
    hidden_pathways_dropout = Dropout(args.get('dropout', 0.5))(hidden_pathways)
    output = Dense(1, activation='sigmoid', name='output')(hidden_pathways_dropout)
    
    model = Model(inputs=x_input, outputs=output)

    return model
