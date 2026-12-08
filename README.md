# Wikispeedia Social Network Analysis & Link Prediction

University project for **Introduction to Social Networks**: Social Network Analysis (Part A using Cytoscape Desktop 3.10 + Python) and Machine Learning Link Prediction (Part B) on the [Stanford SNAP Wikispeedia](https://snap.stanford.edu/data/wikispeedia.html) dataset.

## Repository Structure

```text
Wikispeedia_SNA/
├── README.md
├── .gitignore
├── Project Introduction to Social Networks.pdf
├── PartB_ML_Clean_NoComments.ipynb
├── PartB_ML_Explained_For_Everyone.ipynb
├── PartB_ML_Report_Wikispeedia.docx
├── notebooks for Part A/       # Part A data preparation & post-Cytoscape analysis notebooks
│   ├── PartA_01_Cytoscape_Data_Preparation.ipynb
│   └── partA_after_Cytoscape.ipynb
├── data/
│   ├── raw/                    # Raw Stanford SNAP Wikispeedia TSVs and distance matrix
│   ├── prepared/               # Clean TSVs, Cytoscape session (graph.cys), and Cytoscape table exports
│   ├── part_b_handoff/         # Merged Cytoscape node features, directed edges, and manifest for Part B
│   └── part_b_outputs/         # Part B splits, before/after SNA metrics, ROC/confusion plots, and feature importance
└── outputs/
    └── part_a/                 # Part A Word report (.docx) and full 4,604 x 4,604 dense adjacency matrix CSV
```

## Part A Verified Summary (Directed Hyperlink Network)

- **Nodes:** `4,604` Wikipedia articles (`12` isolated articles preserved via Cytoscape network merge)
- **Directed Edges:** `119,882` hyperlinks (`110` self-loops, `13,235` multi-edge/reciprocal node pairs)
- **Cytoscape NetworkAnalyzer (Directed):**
  - Density: `0.006` (`0.005657` exact)
  - Clustering Coefficient: `0.182`
  - Characteristic Path Length: `3.203` | Diameter: `9` | Radius: `1`
  - Avg. Number of Neighbors: `46.280`
- **Connectivity:** `14` Weakly Connected Components (largest WCC: `4,589` / `99.67%`), `531` Strongly Connected Components (largest SCC: `4,051` / `87.99%`)
- **Community Detection (Cytoscape `clusterMaker2` GLay):** `22` communities, undirected modularity $Q = 0.2721$
- **Matrix Representation:** `4,604 × 4,604` full directed adjacency matrix (`99.4344%` sparsity) saved as `outputs/part_a/adjacency_matrix_full.csv`
- **Report & Session:** `outputs/part_a/Part_A_Report_Wikispeedia_SNA.docx` and `data/prepared/graph.cys`

## Part B (Link Prediction)

- **Handoff Inputs (`data/part_b_handoff/`):** `cytoscape_extracted_nodes.csv` (`4,604 × 24`), `directed_edges.csv` (`119,882 × 2`), and `handoff_manifest.json`.
- **ML Notebooks & Report:** `PartB_ML_Clean_NoComments.ipynb`, `PartB_ML_Explained_For_Everyone.ipynb`, `PartB_ML_Report_Wikispeedia.docx`, and outputs in `data/part_b_outputs/`.
