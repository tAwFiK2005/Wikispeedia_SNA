# Wikispeedia Social Network Analysis & Link Prediction

University project for **Introduction to Social Networks**: Social Network Analysis (Part A using Cytoscape Desktop 3.10 + Python) and Machine Learning Link Prediction preparation (Part B) on the [Stanford SNAP Wikispeedia](https://snap.stanford.edu/data/wikispeedia.html) dataset.

## Repository Structure

```text
Wikispeedia_SNA/
├── README.md
├── .gitignore
├── notebooks for Part A/       # Part A data preparation & post-Cytoscape analysis notebooks
│   ├── PartA_01_Cytoscape_Data_Preparation.ipynb
│   └── partA_after_Cytoscape.ipynb
└── data/
    ├── raw/                    # Raw Stanford SNAP Wikispeedia TSVs and distance matrix
    ├── prepared/               # Clean TSVs, Cytoscape session (graph.cys), and Cytoscape table exports
    └── part_b_handoff/         # Merged Cytoscape node features, directed edges, and sparse matrix for Part B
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
- **Matrix Representation:** `4,604 × 4,604` directed SciPy CSR sparse matrix (`99.4344%` sparsity) saved as `data/part_b_handoff/adjacency_matrix_directed.npz`

## Next Stage: Part B (Link Prediction)

Inputs are staged in `data/part_b_handoff/`:
- `cytoscape_extracted_nodes.csv` (`4,604 × 24` merged NetworkAnalyzer + GLay attributes)
- `directed_edges.csv` (`119,882 × 2` positive directed links)
- `adjacency_matrix_directed.npz` (`4,604 × 4,604` CSR matrix aligned to `article_index`)
- `handoff_manifest.json` (metadata and train/test anti-leakage reminder)
