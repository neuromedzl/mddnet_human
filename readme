🧠 MDD-Net: Adapting P-NET for Major Depressive Disorder (MDD)

A reproducible guide for replicating our work adapting the P-NET (Prostate Cancer) codebase to build a new Biologically Informed Neural Network (BINN) called MDD-Net for binary classification (MDD vs. Control) using post-mortem human brain gene expression data.

📘 Objective

To repurpose and modernize the P-NET pipeline for psychiatric transcriptomics, creating a fully operational, TensorFlow 2–compatible, interpretable BINN architecture aligned with Reactome, KEGG, and GO pathways.

⚙️ 1. Project Initialization
# Create project directory
mkdir /home/zlli/mddnet_human
cd /home/zlli/mddnet_human

# Create subdirectories
mkdir -p data model pipeline train utils analysis preprocessing

Copy core logic from the original P-NET source:
cp -r /home/zlli/pnet_prostate_paper-master/model/* model/
cp -r /home/zlli/pnet_prostate_paper-master/pipeline/* pipeline/
cp /home/zlli/pnet_prostate_paper-master/train/run_me.py train/
cp /home/zlli/pnet_prostate_paper-master/utils/*.py utils/
cp /home/zlli/pnet_prostate_paper-master/data/gmt_reader.py data/
cp -r /home/zlli/pnet_prostate_paper-master/deepexplain .
cp /home/zlli/pnet_prostate_paper-master/config_path.py .
cp /home/zlli/pnet_prostate_paper-master/data/data_access.py data/
cp /home/zlli/pnet_prostate_paper-master/preprocessing/pre.py preprocessing/

Initialize module imports
touch model/__init__.py data/__init__.py pipeline/__init__.py \
      utils/__init__.py train/__init__.py model/builders/__init__.py \
      preprocessing/__init__.py

🧩 2. Environment Setup
Create and activate the environment
conda create --name mdd_net python=3.9 -y
conda activate mdd_net

Install required packages
pip install tensorflow==2.12.0 pandas==2.0.3 numpy==1.23.5 \
            scikit-learn==1.2.2 pyyaml seaborn matplotlib


🧠 Tip: For reproducibility, record pip freeze > requirements.txt once the setup works.

🧬 3. Data & Pathway Preparation

Data conversion script:
Create data/prepare_mdd_data.py to:

Read YAML metadata (phenotype, brain region mapping).

Split data into:

Training + validation pool

Independent test set (e.g., GSE101521)

Save .npy arrays:

train_val_data.npy
train_val_labels.npy
cross_validation_splits.npy
gene_list.txt


Pathway combination:
Merge Reactome, KEGG, and GO pathway files:

mkdir -p data/pathways/MDD_Combined

cat /path/to/reactome.gmt /path/to/kegg.gmt /path/to/go.gmt \
    > data/pathways/MDD_Combined/all_pathways.gmt

cat /path/to/reactome_relations.txt /path/to/kegg_relations.txt /path/to/go_relations.txt \
    > data/pathways/MDD_Combined/all_relations.txt

🔧 4. Code Modernization & Debugging Journey
Task	Description
Python 2 → 3	Converted entire codebase using 2to3 -w .
TensorFlow 1 → 2	Updated all keras.* imports to tensorflow.keras.* via sed
Legacy Cleanup	Removed all theano imports and outdated backend configs
run_me.py	Rewritten with argparse for cleaner CLI and --params_file input
data_access.py	Simplified to load .npy gene expression data directly
preprocessing/pre.py	Replaced with a modern standard_scale utility
crossvalidation_pipeline.py	Reimplemented to handle NumPy-based data, KFold splits, and SparseTF layers
mdd_models.py	Redesigned to build the new MDD-Net architecture compatible with the pathway mask
pathway_connection.py	Fixed alignment logic between expression matrix genes and pathway .gmt file
logging & checkpoints	Updated to automatically create _logs/MDD_exp_2_all_pathways/ckpt/ for each CV fold
🧠 5. Model Architecture Overview (MDD-Net)
Input (20,046 genes)
│
├── Dense(20,046)           ← initial dense layer (temporary, later removed)
│       Params: ~401M
│
├── Dropout(0.2)
│
├── SparseTF(1,473 pathways)
│       Params: 50,282  (biological mask)
│
├── Dropout(0.3)
│
└── Dense(1, sigmoid)       ← output: MDD (1) vs Control (0)
        Params: 1,474

🧪 6. Training Execution

Run the full pipeline:

/home/zlli/anaconda3/envs/mdd_net/bin/python train/run_me.py \
    --params_file train/params/MDD/mdd_exp_2_all_pathways.py

Outputs:

Logs: _logs/MDD_exp_2_all_pathways/

Checkpoints: _logs/MDD_exp_2_all_pathways/ckpt/model_fold_*.h5

Epoch metrics: training & validation accuracy/loss per fold

🚧 Note: GPU was unavailable (Cannot dlopen GPU libraries), so training runs on CPU (~13s/epoch). The model generalizes well (val acc ≈ 0.93–0.95).

📊 7. Model Interpretation and Visualization

After training, interpret and visualize feature importance and performance metrics.

Run the analysis script:
/home/zlli/anaconda3/envs/mdd_net/bin/python analysis/make_figures.py

Outputs:

Figures (saved in _plots/MDD_exp_2_all_pathways/):

roc_cv.png – ROC across CV folds

pr_cv.png – PR curve

confusion_agg.png – aggregate confusion matrix

top_pathways_bar.png – top 20 pathways

pathway_stability_heatmap.png – foldwise stability of pathway importance

Results (saved in analysis/results/MDD_exp_2/):

metrics_cv.csv

pathway_importance_mean.csv

gene_importance_mean.csv

🧭 8. Future Improvements
Planned Update	Purpose
Remove Dense(20k)	Drastically reduce params to ~50k and prevent overfitting
Add EarlyStopping (patience=8–10)	Halt at best val_loss
Add L1/L2 regularization	Stabilize SparseTF weights
Class weighting	Handle phenotype imbalance
GPU optimization	Switch to TensorFlow ≥2.16 (CUDA 12.x compatible)
🗂️ Directory Structure Summary
mddnet_human/
├── analysis/
│   ├── make_figures.py
│   └── results/
│       ├── metrics_cv.csv
│       ├── pathway_importance_mean.csv
│       └── gene_importance_mean.csv
├── data/
│   ├── processed/
│   │   ├── train_val_data.npy
│   │   ├── train_val_labels.npy
│   │   └── cross_validation_splits.npy
│   └── pathways/MDD_Combined/
│       ├── all_pathways.gmt
│       └── all_relations.txt
├── model/
│   └── builders/mdd_models.py
├── pipeline/
│   └── crossvalidation_pipeline.py
├── preprocessing/pre.py
├── train/
│   ├── run_me.py
│   └── params/MDD/mdd_exp_2_all_pathways.py
└── _logs/MDD_exp_2_all_pathways/
    └── ckpt/model_fold_*.h5
