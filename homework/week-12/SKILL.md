---
name: clustering-analysis-report
description: Explore and compare unsupervised clustering methods on a dataset, choose a final method using label-free criteria, and summarize the results in a one-page analysis report.
---

Invocation
Use this skill only when the user explicitly invokes clustering-analysis-report. Do not load or apply it automatically. Dataset details, feature columns, identifiers, labels, and analysis goals must be supplied separately.
Analysis
1. Confirm observations, features, variable types, missingness, sample size, and whether rows are the intended clustering units. Exclude identifiers and known labels from fitting unless explicitly requested otherwise.
2. Preprocess appropriately: handle missing values, remove unusable features, and center/scale when justified. For high-dimensional data, consider PCA or another reduction fitted without using known labels; use embeddings for visualization only unless deliberately included in the clustering pipeline.
3. Try at least three genuinely different clustering algorithms, including suitable choices from K-means, hierarchical clustering, spectral clustering, Gaussian mixtures, DBSCAN, or others. An embedding alone does not count as a clustering algorithm.
4. Tune each method fairly. Consider plausible cluster counts and method-specific settings. Use label-free criteria such as silhouette score, Calinski-Harabasz score, Davies-Bouldin score, stability under resampling/initialization, separation, and interpretability. State the criteria and resolve trade-offs explicitly.
5. Select one final method using only the clustering features and label-free evidence. Known class labels, outcomes, or metadata may be used only after selection for interpretation or external validation.
6. For the selected method, summarize cluster sizes and characteristics, create one meaningful visual (for example a PCA/UMAP projection colored by selected clusters or a dendrogram when appropriate), and interpret the main structure cautiously.
7. Check reproducibility, random seeds, calculations, and agreement between narrative, figure, and reported numbers.
Required report
Generate a clearly readable analysis report limited to one printed page, including all text, figures, and tables. Present clustering results from ONLY the selected method. Briefly name the other algorithms considered and summarize the selection criteria or rationale, but do not show their cluster assignments, plots, or detailed results. Include the selected method/settings, preprocessing, key selection evidence, one meaningful visual, concise interpretation, and limitations. Do not include generic clustering background. Never invent numerical results.