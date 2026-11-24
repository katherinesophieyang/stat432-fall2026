# LDA/QDA Classification Report Skill

## Invocation

Use this skill only when the user explicitly provides or references this SKILL.md and asks to apply it. Do not auto-activate it. Dataset, response column, predictor columns, and any coding rules must be supplied in the invocation, never assumed here.

## Objective

Find a strong classifier using only LDA, QDA, or their probability-weighted blends. Produce a readable statistical report occupying at most one printed page, containing a figure, a table, and numerical model results. Ensure the evaluation is reproducible and free of test-set leakage.

## Required inputs

- Dataset or training data file, response name, predictor names, and any encoding instructions.
- Optional random seed; use and report a fixed seed if none supplied.
- Identify classification labels, missing values, and sample size. Explain exclusions.

## Analysis protocol

1. Before inspecting model results, reserve a stratified 20% test set; use 80% for training. Do not use the held-out test set for model choice, preprocessing design, or tuning.
2. On the training portion, create one fixed stratified 5-fold cross-validation split and reuse the exact folds for every candidate. Use misclassification rate as the primary selection criterion; show the mean fold error. If classes are too small for five folds, use fewer stratified folds and say why.
3. Compare at least ordinary LDA and ordinary QDA, with empirical class priors estimated from each fitting subset. Optionally consider PCA followed by LDA/QDA, using a few prespecified component counts, and/or LDA/QDA probability blends with prespecified weights. Never use classifiers other than LDA, QDA, or their combinations.
4. Within each fold, learn all preprocessing (imputation, scaling, PCA, etc.) on that fold’s training observations only. Apply fitted transformations unchanged to its validation fold. Fit each classifier only on the fold’s training subset. For a blend, combine aligned class-probability columns before taking the largest probability.
5. Record failures such as singular covariance matrices. Do not silently discard failed folds or leak information across CV folds. Flag invalid candidate settings and explain why. Select the candidate with the smallest mean CV misclassification rate; break ties in favor of the simpler model.
6. Refit the selected candidate and its preprocessing from scratch using the complete training portion. Predict the untouched test set exactly once. Report its misclassification rate and the number of test errors / test cases. Do not change models or settings after viewing this result.
7. Check factor levels and probability column ordering, dimensions, class counts, missing values, and whether every figure/table is consistent with computed results.

## One-page report layout

- **Title and data:** response, number of predictors, training/test sizes, seed, and split/CV design.
- **Methods:** brief candidate model list, preprocessing choices, and primary metric.
- **Table:** candidate models and their mean 5-fold CV misclassification rates; mark the selected candidate. Note any fitting failures.
- **Figure:** a compact, legible comparison plot of CV misclassification rates, with labeled axes and a legend if needed.
- **Results:** selected model and settings, CV error, held-out test error, and count misclassified / test sample size.
- **Interpretation and limitations:** 2-4 concise sentences on comparative results, sampling variability, assumptions, and any class imbalance or instability.

Keep the report within one printed page at ordinary readable font size. Put code and implementation details outside the one-page report when requested. Never invent numerical results; if data are unavailable, request them and provide no fabricated table or figure. After generating the report, inspect it for correctness and layout.
