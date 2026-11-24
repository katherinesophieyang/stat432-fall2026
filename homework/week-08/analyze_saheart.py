from __future__ import annotations

import base64
import io
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.model_selection import StratifiedKFold, train_test_split


SEED = 43217
PREDICTORS = [
    "sbp",
    "tobacco",
    "ldl",
    "adiposity",
    "famhist",
    "typea",
    "obesity",
    "alcohol",
    "age",
]
CANDIDATES = [
    ("LDA", "lda", None),
    ("QDA", "qda", None),
    ("Blend (QDA weight 0.25)", "blend", 0.25),
    ("Blend (QDA weight 0.50)", "blend", 0.50),
    ("Blend (QDA weight 0.75)", "blend", 0.75),
]


def probabilities(method: str, weight: float | None, x_fit, y_fit, x_eval):
    models = {}
    captured = []
    methods = ("lda", "qda") if method == "blend" else (method,)
    for base_method in methods:
        estimator = (
            LinearDiscriminantAnalysis(solver="svd")
            if base_method == "lda"
            else QuadraticDiscriminantAnalysis(reg_param=0.0)
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            estimator.fit(x_fit, y_fit)
            predicted = estimator.predict_proba(x_eval)
        captured.extend(str(item.message) for item in caught)
        if list(estimator.classes_) != [0, 1]:
            raise ValueError(f"Unexpected class order: {estimator.classes_}")
        if predicted.shape != (len(x_eval), 2) or not np.allclose(
            predicted.sum(axis=1), 1
        ):
            raise ValueError("Invalid probability dimensions or row sums.")
        models[base_method] = predicted

    if method == "blend":
        assert weight is not None
        result = (1 - weight) * models["lda"] + weight * models["qda"]
    else:
        result = models[method]
    return result, captured


def render_report(
    *,
    sample_size: int,
    excluded: int,
    train_count: int,
    test_count: int,
    class_counts: dict[int, int],
    fold_errors: dict[str, list[float | None]],
    candidate_status: dict[str, list[str]],
    selected_name: str,
    cv_means: dict[str, float | None],
    test_errors: int,
    test_error: float,
    elapsed: float,
    output_path: Path,
) -> None:
    names = [candidate[0] for candidate in CANDIDATES]
    rates = [cv_means[name] for name in names]

    figure, axis = plt.subplots(figsize=(7.1, 2.25), layout="constrained")
    positions = np.arange(len(names))
    valid = [i for i, value in enumerate(rates) if value is not None]
    axis.plot(
        valid,
        [rates[i] for i in valid],
        color="#236192",
        marker="o",
        linewidth=1.8,
        markersize=5,
    )
    for i in valid:
        axis.annotate(
            f"{rates[i]:.3f}",
            (i, rates[i]),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    selected_index = names.index(selected_name)
    axis.scatter(
        [selected_index],
        [rates[selected_index]],
        s=85,
        facecolors="none",
        edgecolors="#b33a3a",
        linewidths=1.5,
        label="Selected",
        zorder=3,
    )
    axis.set_xticks(
        positions,
        ["LDA", "QDA", "Blend\n0.25", "Blend\n0.50", "Blend\n0.75"],
    )
    axis.set_ylabel("Mean 5-fold CV misclassification rate")
    axis.set_ylim(bottom=0)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, loc="upper right")
    buffer = io.BytesIO()
    figure.savefig(buffer, format="svg")
    plt.close(figure)
    chart = base64.b64encode(buffer.getvalue()).decode("ascii")

    rows = []
    failures = []
    warnings_seen = []
    for name in names:
        status = "OK"
        if candidate_status[name]:
            status = "Warning" if fold_errors[name] and all(
                value is not None for value in fold_errors[name]
            ) else "Failed"
        if status == "Failed":
            failures.append(f"{name}: " + "; ".join(candidate_status[name]))
        elif status == "Warning":
            warnings_seen.append(f"{name}: " + "; ".join(candidate_status[name]))
        rate = cv_means[name]
        formatted_rate = "Not valid" if rate is None else f"{rate:.4f}"
        mark = "Yes" if name == selected_name else ""
        rows.append(
            f"<tr><td>{name}</td><td>{formatted_rate}</td>"
            f"<td>{status}</td><td>{mark}</td></tr>"
        )

    status_note = ""
    if failures:
        status_note += (
            "<p><strong>Fitting failures:</strong> "
            + " ".join(failures)
            + " Any candidate with a failed fold was invalidated rather than "
            "averaged over fewer folds.</p>"
        )
    if warnings_seen:
        status_note += (
            "<p><strong>Warnings recorded:</strong> "
            + " ".join(warnings_seen)
            + "</p>"
        )

    excluded_text = (
        f"{excluded} rows excluded for missing selected values."
        if excluded
        else "No rows excluded; no missing selected values."
    )
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SAheart LDA/QDA classification report</title>
<style>
@page {{ size: letter; margin: 0.48in; }}
* {{ box-sizing: border-box; }}
body {{ max-width: 8in; margin: 0 auto; color: #20252b;
  font: 10pt/1.25 Arial, sans-serif; }}
h1 {{ margin: 0 0 3pt; color: #193b56; font-size: 17pt; }}
h2 {{ margin: 0 0 4pt; color: #193b56; font-size: 11pt; }}
p {{ margin: 3pt 0; }}
.meta {{ color: #3f4c56; font-size: 9pt; }}
.columns {{ display: grid; grid-template-columns: 1fr 1.25fr; gap: 14pt;
  margin-top: 9pt; }}
table {{ width: 100%; border-collapse: collapse; font-size: 8.8pt; }}
th, td {{ padding: 3pt 4pt; border-bottom: 1px solid #d7dfe5; text-align: left; }}
th {{ background: #edf2f5; }}
td:nth-child(2), td:nth-child(4) {{ text-align: center; }}
figure {{ margin: 6pt 0 0; }}
figure img {{ display: block; width: 100%; height: auto; }}
.result {{ margin-top: 8pt; padding: 7pt 9pt; background: #f2f6f8; }}
.small {{ font-size: 8.6pt; }}
.interpretation {{ margin-top: 7pt; }}
.footer {{ margin-top: 5pt; color: #5b6670; font-size: 8pt; }}
@media screen {{ body {{ padding: 18px; }} }}
@media print {{
  body {{ width: 100%; max-width: none; }}
  .columns {{ grid-template-columns: 1fr 1.25fr; }}
  tr, figure, .result {{ break-inside: avoid; }}
}}
</style>
</head>
<body>
<h1>SAheart: LDA, QDA, and posterior blends</h1>
<p class="meta"><strong>Data:</strong> {sample_size} observations; response <code>chd</code> (0/1);
  9 predictors ({", ".join(PREDICTORS)}). <code>famhist</code>: Absent=1, Present=2.
  Class counts: chd=0, {class_counts[0]}; chd=1, {class_counts[1]}.
  {excluded_text}</p>
<p class="meta"><strong>Design:</strong> seed {SEED}; stratified 80/20 split
  ({train_count} training / {test_count} test); one fixed stratified 5-fold CV
  on training data. Test set withheld until model selection.</p>
<div class="columns">
  <section>
    <h2>Methods and CV results</h2>
    <p class="small">Candidates: ordinary LDA, ordinary QDA, and probability blends
      with QDA weights 0.25, 0.50, and 0.75. Empirical class priors; no additional
      preprocessing. Select the smallest mean fold misclassification rate; ties
      favor the simpler candidate. Blend probabilities are aligned by class before
      classification at the 0.5 cutoff.</p>
    <table>
      <thead><tr><th>Candidate</th><th>Mean CV error</th><th>Status</th><th>Selected</th></tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
    {status_note}
  </section>
  <section>
    <h2>Training-only model comparison</h2>
    <figure><img alt="Mean stratified five-fold CV misclassification rates"
      src="data:image/svg+xml;base64,{chart}"></figure>
  </section>
</div>
<section class="result">
  <h2>Held-out test result</h2>
  <p><strong>Selected:</strong> {selected_name}.
    <strong>Mean CV error:</strong> {cv_means[selected_name]:.4f}.
    <strong>Test error:</strong> {test_error:.4f} ({test_errors}/{test_count} cases).</p>
</section>
<section class="interpretation">
  <h2>Interpretation and limitations</h2>
  <p>LDA assumes a shared within-class covariance matrix, whereas QDA estimates
    separate covariance matrices; the latter can be less stable with limited class
    samples. The test estimate is based on one held-out split and is subject to
    sampling variability, especially given the class counts above. Neither this
    split nor the CV result establishes external predictive performance.</p>
</section>
<p class="footer">Reproducible Python analysis; execution time {elapsed:.2f} seconds.
  The test set was evaluated once after CV-based selection.</p>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")


def main() -> None:
    started = time.perf_counter()
    root = Path(__file__).resolve().parent
    data_path = root / "data" / "saheart.csv"
    report_path = root / "SAheart_LDA_QDA_report.html"
    df = pd.read_csv(data_path)
    expected = PREDICTORS + ["chd"]
    missing_columns = sorted(set(expected) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    if not set(df["famhist"].dropna().unique()).issubset({"Absent", "Present"}):
        raise ValueError("Unexpected famhist levels.")
    df["famhist"] = df["famhist"].map({"Absent": 1, "Present": 2})
    missing_mask = df[expected].isna().any(axis=1)
    excluded = int(missing_mask.sum())
    data = df.loc[~missing_mask, expected].copy()
    if not set(data["chd"].unique()).issubset({0, 1}):
        raise ValueError("chd must use the Homework 7 labels 0 and 1.")
    if data["chd"].nunique() != 2:
        raise ValueError("Both response classes must be present.")

    x = data[PREDICTORS].to_numpy(dtype=float)
    y = data["chd"].to_numpy(dtype=int)
    class_counts = {int(label): int(count) for label, count in
                    data["chd"].value_counts().sort_index().items()}
    train_idx, test_idx = train_test_split(
        np.arange(len(y)),
        test_size=0.20,
        random_state=SEED,
        stratify=y,
    )
    if np.intersect1d(train_idx, test_idx).size:
        raise AssertionError("Training and test rows overlap.")
    x_train, y_train = x[train_idx], y[train_idx]
    x_test, y_test = x[test_idx], y[test_idx]

    smallest_class = int(pd.Series(y_train).value_counts().min())
    folds = min(5, smallest_class)
    if folds < 2:
        raise ValueError("Too few training examples for stratified CV.")
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED + 1)
    splits = list(cv.split(x_train, y_train))
    validation_counts = np.zeros(len(y_train), dtype=int)
    fold_errors: dict[str, list[float | None]] = {
        name: [] for name, _, _ in CANDIDATES
    }
    candidate_status: dict[str, list[str]] = {
        name: [] for name, _, _ in CANDIDATES
    }

    for fold_number, (fit_idx, valid_idx) in enumerate(splits, start=1):
        validation_counts[valid_idx] += 1
        x_fit, y_fit = x_train[fit_idx], y_train[fit_idx]
        x_valid, y_valid = x_train[valid_idx], y_train[valid_idx]
        base_results = {}
        for base_method in ("lda", "qda"):
            try:
                result, captured = probabilities(
                    base_method, None, x_fit, y_fit, x_valid
                )
                base_results[base_method] = result
                if captured:
                    for name, method, _ in CANDIDATES:
                        if method == base_method or method == "blend":
                            candidate_status[name].append(
                                f"fold {fold_number}: {'; '.join(captured)}"
                            )
            except Exception as error:
                base_results[base_method] = None
                for name, method, _ in CANDIDATES:
                    if method == base_method or (
                        method == "blend" and base_method in ("lda", "qda")
                    ):
                        candidate_status[name].append(
                            f"fold {fold_number}: {type(error).__name__}: {error}"
                        )

        for name, method, weight in CANDIDATES:
            if method == "blend":
                if base_results["lda"] is None or base_results["qda"] is None:
                    fold_errors[name].append(None)
                    continue
                assert weight is not None
                probs = (1 - weight) * base_results["lda"] + weight * base_results["qda"]
            else:
                probs = base_results[method]
                if probs is None:
                    fold_errors[name].append(None)
                    continue
            predicted = np.where(probs[:, 1] >= 0.5, 1, 0)
            fold_errors[name].append(float(np.mean(predicted != y_valid)))

    if not np.all(validation_counts == 1):
        raise AssertionError("CV validation folds do not partition training data.")
    cv_means = {}
    for name, errors in fold_errors.items():
        cv_means[name] = (
            float(np.mean(errors))
            if len(errors) == folds and all(error is not None for error in errors)
            else None
        )
    eligible = [
        name for name in [candidate[0] for candidate in CANDIDATES]
        if cv_means[name] is not None
    ]
    if not eligible:
        raise RuntimeError(
            "Every candidate failed in at least one fold: "
            + str(candidate_status)
        )
    selected_name = min(
        eligible,
        key=lambda name: (
            cv_means[name],
            [candidate[0] for candidate in CANDIDATES].index(name),
        ),
    )

    selected = next(candidate for candidate in CANDIDATES if candidate[0] == selected_name)
    _, method, weight = selected
    test_probabilities, test_warnings = probabilities(
        method, weight, x_train, y_train, x_test
    )
    if test_warnings:
        candidate_status[selected_name].extend(
            f"final training fit: {warning}" for warning in test_warnings
        )
    test_predictions = np.where(test_probabilities[:, 1] >= 0.5, 1, 0)
    test_errors = int(np.sum(test_predictions != y_test))
    test_error = test_errors / len(y_test)

    render_report(
        sample_size=len(df),
        excluded=excluded,
        train_count=len(train_idx),
        test_count=len(test_idx),
        class_counts=class_counts,
        fold_errors=fold_errors,
        candidate_status=candidate_status,
        selected_name=selected_name,
        cv_means=cv_means,
        test_errors=test_errors,
        test_error=test_error,
        elapsed=time.perf_counter() - started,
        output_path=report_path,
    )
    print(f"Rows: {len(data)} (excluded for missing values: {excluded})")
    print(f"chd counts: {class_counts}")
    print(f"Seed: {SEED}; train: {len(train_idx)}; test: {len(test_idx)}")
    print(f"Stratified CV folds: {folds}")
    print("Mean fold misclassification rates:")
    for name, _, _ in CANDIDATES:
        rate = cv_means[name]
        status = "OK" if not candidate_status[name] else "; ".join(candidate_status[name])
        print(f"  {name}: {'invalid' if rate is None else f'{rate:.6f}'} [{status}]")
    print(f"Selected: {selected_name} (mean CV error {cv_means[selected_name]:.6f})")
    print(f"Held-out test: {test_errors}/{len(test_idx)} errors ({test_error:.6f})")
    print(f"Report: {report_path}")
    print(f"Elapsed: {time.perf_counter() - started:.2f} seconds")


if __name__ == "__main__":
    main()
