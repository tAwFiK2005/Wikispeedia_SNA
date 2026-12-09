# Wikispeedia Directed Link Prediction: Before-SNA vs. After-SNA Machine Learning Evaluation

**Introduction to Social Networks — Final Project Report (Part B)**

**Student Name(s):** [Edit Your Name(s)] | **Student ID(s):** [Edit ID(s)] | **Dataset:** [Stanford SNAP Wikispeedia](https://snap.stanford.edu/data/wikispeedia.html)

> **Executive Summary:** We formulate directed hyperlink prediction on the Stanford SNAP Wikispeedia network (4,604 articles, 119,772 valid directed links) and evaluate Logistic Regression and Random Forest on an identical stratified 60 / 20 / 20 Train / Validation / Test split (`RANDOM_SEED = 68`). Using only non-network title features (Before-SNA), the models achieve `0.6688` and `0.7223` ROC-AUC (`0.4555` and `0.4927` F1-Score). Adding Social Network Analysis features (Cytoscape node centralities, GLay communities, and training-graph pair topology) raises unseen test performance to `0.9571` and `0.9599` ROC-AUC (`+0.2883` / `+0.2376`) and `0.8152` / `0.8221` F1-Score (`+0.3597` / `+0.3294`), confirming the decisive predictive power of network structure.

---

## 1. Problem Definition and Dataset Overview

The Part B machine learning task is **Directed Link Prediction**: given an ordered pair of Wikipedia articles `(source, target)`, predict whether a directed hyperlink `source -> target` exists (`label = 1`) or is unobserved (`label = 0`). The hyperlink graph is modeled strictly as **directed** because only 22.2% of links in Wikispeedia are reciprocal — an observed link from article A to article B does not imply a link from B to A.

**Table 1: Wikispeedia Dataset Summary and Leakage Audit**

| Dataset Property | Observed Value | Role in Part B Pipeline |
| --- | ---: | --- |
| Unique articles (`articles.tsv`) | 4,604 | Full node universe for negative sampling & decoded titles (12 isolated) |
| Raw directed links (`links.tsv`) | 119,882 | 110 self-loops removed -> 119,772 valid directed links (labels only) |
| Reciprocal directed edges | 26,580 | 22.2% of valid links; confirms asymmetric directed structure |
| Directed graph density | 0.566% | 119,772 links out of 21,192,212 possible non-self directed pairs |
| Cytoscape export (`cytoscape_extracted_nodes.csv`) | 4,604 x 24 | Used only in After-SNA (centralities, degrees, GLay communities) |
| Excluded files (`paths_*`, distance matrix, HTML) | Excluded | Prevent label leakage (walk steps & distance = 1 directly reveal links) |

*Source: Stanford SNAP Wikispeedia dataset (`data/raw/`) and Part A Cytoscape handoff (`data/part_b_handoff/`).*

---

## 2. Pair Generation, 60 / 20 / 20 Split, and Anti-Leakage Design

Because `links.tsv` records only positive links, we construct a balanced-protocol binary classification dataset while avoiding the computational explosion of enumerating all 21.19 million possible non-edges:

- **Positive examples (`label = 1`):** All 119,772 unique non-self directed links.
- **Negative examples (`label = 0`):** 359,316 non-existing directed pairs sampled uniformly without replacement at a **1:3 positive-to-negative ratio** (25.0% positive, 75.0% negative; 479,088 pairs total) with `RANDOM_SEED = 68`. Self-loops and observed links are strictly excluded.
- **Rationale for 1:3 ratio:** Enumerating all 21.19M pairs produces extreme 1:176 imbalance and heavy memory cost, while 1:1 hides class imbalance. A 1:3 ratio maintains realistic moderate imbalance while staying fast and reproducible.
- **Stratified 60 / 20 / 20 split:** Saved to `data/part_b_outputs/splits/` (`train_pairs.csv`, `val_pairs.csv`, `test_pairs.csv`) containing only `(source, target, label)` with verified zero overlap across all three splits.

**Table 2: Stratified 60 / 20 / 20 Split Breakdown (`RANDOM_SEED = 68`)**

| Split | Share | Total Pairs | Positives (`1`) | Negatives (`0`) | Role |
| --- | ---: | ---: | ---: | ---: | --- |
| Train | 60% | 287,452 | 71,863 | 215,589 | Fit TF-IDF, scalers, training graph `G_train`, and models |
| Validation | 20% | 95,818 | 23,954 | 71,864 | Select `C` / `max_depth` and tune F1 threshold `t*` |
| Unseen Test | 20% | 95,818 | 23,955 | 71,863 | Final untouched Before- vs. After-SNA evaluation |

*Note: All preprocessing steps (TF-IDF vocabulary/IDF, feature scaling, and training graph construction) are fitted exclusively on the 60% Train split.*

---

## 3. Stage 1 — Machine Learning Before SNA

In the Before-SNA stage, no graph or network-derived features are computed. Using strictly URL-decoded article titles from `articles.tsv` (with character 3-5 gram TF-IDF fitted exclusively on unique titles in the 60% Train split), we engineer **21 non-network pair features**:

- **Directional title surface features (13):** `src_char_len`, `tgt_char_len`, `char_len_diff`, `char_len_ratio`, `src_word_count`, `tgt_word_count`, `word_count_diff`, `src_has_digit`, `tgt_has_digit`, `src_has_paren`, `tgt_has_paren`, `src_cap_token_ratio`, and `tgt_cap_token_ratio`.
- **Pairwise lexical similarity features (8):** `shared_word_count`, `word_jaccard`, `char_trigram_jaccard`, `title_tfidf_cosine`, `src_in_tgt`, `tgt_in_src`, `same_first_char`, and `common_prefix_ratio`.

### 3.1 Before-SNA Unseen Test Results

Both models handle the 1:3 class imbalance via balanced class weights (`class_weight="balanced"` for Logistic Regression; `class_weight="balanced_subsample"` for Random Forest) and validation-tuned F1 thresholds (`t*`). A Majority-Class Dummy baseline is included for reference.

**Table 3: Before-SNA Performance on the Unseen 20% Test Set (95,818 Pairs)**

| Model (Before-SNA) | Val Config | Val `t*` | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority Baseline (Dummy) | `most_frequent` | 0.50 | 0.7500 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Logistic Regression | `C = 0.1` | 0.53 | 0.6382 | 0.3651 | 0.6053 | 0.4555 | 0.6688 |
| Random Forest | `max_depth = 20` | 0.48 | 0.6264 | 0.3730 | 0.7257 | 0.4927 | 0.7223 |

*Source: `data/part_b_outputs/before_sna/metrics_comparison.csv`.*

Both models clearly outperform random guessing (`ROC-AUC = 0.5000`) and the majority dummy (`F1 = 0.0000`). Random Forest beats Logistic Regression (`+0.0535` ROC-AUC, `+0.0372` F1) by capturing nonlinear interactions between target title generality (`tgt_char_len`, `tgt_word_count` — short general concepts such as *Europe* or *Water* receive far more links than long specific titles) and lexical similarity. However, Precision stays modest (`36.5%-37.3%`) because most genuine Wikipedia hyperlinks connect topically related articles whose titles share zero words (e.g., *Albert Einstein -> Physics*).

![Before-SNA Confusion Matrices](data/part_b_outputs/before_sna/confusion_matrices.png)

*Figure 1: Before-SNA confusion matrices on the unseen 20% test set for Logistic Regression and Random Forest.*

![Before-SNA Feature Importance](data/part_b_outputs/before_sna/feature_importance.png)

*Figure 2: Before-SNA model interpretation showing Logistic Regression standardized coefficients (left) and Random Forest Gini feature importances (right).*

---

## 4. Stage 2 — Machine Learning After SNA

In the After-SNA stage, we retain the exact same 60 / 20 / 20 splits, the same 21 title features, and the same Logistic Regression and Random Forest validation workflow, and append **31 Social Network Analysis features** (52 features total):

- **Cytoscape node centralities and degrees (20 features, `src_*` and `tgt_*`):** `Indegree`, `Outdegree`, `Degree`, `BetweennessCentrality`, `ClosenessCentrality`, `ClusteringCoefficient`, `AverageShortestPathLength`, `Eccentricity`, `NeighborhoodConnectivity`, and `Stress` from `data/part_b_handoff/cytoscape_extracted_nodes.csv`.
- **Cytoscape community and interaction features (5 features):** `same_glay_cluster` (GLay community match), `pref_attach_directed = log(1 + src_Outdegree * tgt_Indegree)`, `degree_diff`, `closeness_diff`, and `betweenness_prod`.
- **Leak-free training-graph pair topology (6 features on `G_train` only):** Built exclusively from the 71,863 positive links in `train_pairs.csv`: `has_reverse_edge` (reciprocity `target -> source`), `directed_2hop_paths` (`source -> w -> target`), `common_neighbors`, `graph_jaccard`, `adamic_adar`, and `resource_allocation`.

### 4.1 After-SNA Unseen Test Results

**Table 4: After-SNA Performance on the Unseen 20% Test Set (95,818 Pairs)**

| Model (After-SNA) | Val Config | Val `t*` | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | `C = 1.0` | 0.63 | 0.9068 | 0.8080 | 0.8225 | 0.8152 | 0.9571 |
| Random Forest | `max_depth = 16` | 0.55 | 0.9082 | 0.7974 | 0.8483 | 0.8221 | 0.9599 |

*Source: `data/part_b_outputs/after_sna/metrics_comparison.csv`.*

![After-SNA Confusion Matrices](data/part_b_outputs/after_sna/confusion_matrices.png)

*Figure 3: After-SNA confusion matrices on the unseen 20% test set — false positives drop sharply while positive recall exceeds 82% for both models.*

![After-SNA Feature Importance](data/part_b_outputs/after_sna/feature_importance.png)

*Figure 4: After-SNA top 15 features — every top predictor in Random Forest is an SNA feature, led by `resource_allocation`, `common_neighbors`, `adamic_adar`, `directed_2hop_paths`, `pref_attach_directed`, `graph_jaccard`, and `tgt_Indegree`.*

---

## 5. Final Comparison — Before-SNA vs. After-SNA

**Table 5: Direct Before-SNA vs. After-SNA Comparison on the Unseen 20% Test Set**

| Model | Acc Before | Acc After | Acc Gain | F1 Before | F1 After | F1 Gain | AUC Before | AUC After | AUC Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.6382 | 0.9068 | +0.2686 | 0.4555 | 0.8152 | +0.3597 | 0.6688 | 0.9571 | +0.2883 |
| Random Forest | 0.6264 | 0.9082 | +0.2818 | 0.4927 | 0.8221 | +0.3294 | 0.7223 | 0.9599 | +0.2376 |

*Source: `data/part_b_outputs/after_sna/before_vs_after_comparison.csv`.*

![Before vs After Bar Chart](data/part_b_outputs/after_sna/before_vs_after_bars.png)

*Figure 5: Side-by-side comparison of Before-SNA and After-SNA Accuracy, F1-Score, and ROC-AUC on the unseen test set.*

![Combined ROC Overlay](data/part_b_outputs/after_sna/roc_before_vs_after.png)

*Figure 6: Combined 4-curve ROC overlay contrasting Before-SNA (dashed) against After-SNA (solid) across both models.*

---

## 6. Discussion, Limitations, and Conclusion

- **Decisive impact of network features:** Adding SNA features transforms link prediction from a modest lexical baseline (`0.67-0.72` ROC-AUC, `0.46-0.49` F1) into a strong classifier (`0.957-0.960` ROC-AUC, `0.815-0.822` F1, `~90.7%-90.8%` Accuracy). All 15 top Random Forest predictors are SNA features (`resource_allocation = 0.173`, `common_neighbors = 0.137`, `adamic_adar = 0.122`, `directed_2hop_paths = 0.087`, `pref_attach_directed = 0.072`, `graph_jaccard = 0.066`, `tgt_Indegree = 0.050`).
- **Linear vs. nonlinear convergence:** Before SNA, Random Forest strongly outperformed Logistic Regression (`+0.0535` AUC) due to nonlinear title patterns. After SNA, Logistic Regression nearly matches Random Forest (`0.9571` vs. `0.9599` AUC) because engineered topological signals (Adamic-Adar, directed preferential attachment, 2-hop paths, GLay community match) align strongly and monotonically with hyperlink probability.
- **Effect of 1:3 class imbalance:** Under 75% negatives / 25% positives, predicting all `0`s yields 75.0% Accuracy with `0.0000` Precision, `0.0000` Recall, `0.0000` F1, and `0.5000` ROC-AUC. Balanced class weighting combined with validation-set threshold tuning (`t*`) prevented majority-class collapse and lifted After-SNA Precision to `~80%-81%` alongside `~82%-85%` Recall.
- **Limitation 1 — Unobserved links are not confirmed non-links:** Negative pairs (`label = 0`) are absent hyperlinks in the 2007 Wikipedia snapshot, not proof that two articles are unrelated; some predicted false positives may represent valid missing hyperlinks.
- **Limitation 2 — Cytoscape full-graph node metrics:** While all 6 pair-level topological features were computed strictly on `G_train` (zero test-edge leakage), the Cytoscape node columns in `cytoscape_extracted_nodes.csv` were exported during Part A over all 119,882 edges (as noted in `data/part_b_handoff/handoff_manifest.json`). Recomputing node centralities exclusively on `G_train` is recommended for strictly leak-free deployment.

> **Conclusion:** Non-network article title attributes alone provide only limited signal for directed Wikipedia link prediction. Incorporating Social Network Analysis features — local neighborhood overlap, directed path connectivity, node centrality, and community structure — yields a substantial, consistent gain across every evaluation metric for both Logistic Regression and Random Forest.

## References

1. West, R., Pineau, J., & Precup, D. (2009). *Wikispeedia: An Online Game for Inferring Semantic Distances between Concepts.* Proceedings of the 21st International Joint Conference on Artificial Intelligence (IJCAI).
2. West, R., & Leskovec, J. (2012). *Human Wayfinding in Information Networks.* Proceedings of the 21st International World Wide Web Conference (WWW).
3. Stanford Network Analysis Project (SNAP). *Wikispeedia Navigation Paths Dataset.* https://snap.stanford.edu/data/wikispeedia.html
