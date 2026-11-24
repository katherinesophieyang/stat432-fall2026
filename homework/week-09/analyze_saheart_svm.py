from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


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


def build_candidates() -> list[dict[str, float | int | str]]:
    candidates: list[dict[str, float | int | str]] = []
    for cost in (0.01, 0.1, 1, 10, 100):
        candidates.append(
            {
                "kernel": "Linear",
                "short": f"L{len(candidates) + 1}",
                "C": cost,
            }
        )
    for degree in (2, 3, 4):
        for cost in (0.1, 1, 10):
            candidates.append(
                {
                    "kernel": f"Polynomial (d={degree})",
                    "short": f"P{degree}-C{cost:g}",
                    "C": cost,
                    "degree": degree,
                    "gamma": 1 / len(PREDICTORS),
                    "coef0": 1,
                }
            )
    for cost in (0.1, 1, 10):
        for gamma in (0.01, 0.1):
            candidates.append(
                {
                    "kernel": "Radial",
                    "short": f"R-C{cost:g}-g{gamma:g}",
                    "C": cost,
                    "gamma": gamma,
                }
            )
    if len(candidates) > 20:
        raise AssertionError("Candidate count exceeds the assignment limit.")
    return candidates


def make_model(candidate: dict[str, float | int | str]):
    kernel_label = str(candidate["kernel"])
    kernel = (
        "poly"
        if kernel_label.startswith("Polynomial")
        else "rbf"
        if kernel_label == "Radial"
        else "linear"
    )
    options: dict[str, float | int | str] = {
        "C": float(candidate["C"]),
        "kernel": kernel,
        "decision_function_shape": "ovr",
    }
    if kernel == "poly":
        options.update(
            degree=int(candidate["degree"]),
            gamma=float(candidate["gamma"]),
            coef0=float(candidate["coef0"]),
        )
    elif kernel == "rbf":
        options["gamma"] = float(candidate["gamma"])
    return make_pipeline(StandardScaler(), SVC(**options))


def selection_key(candidate: dict[str, float | int | str]):
    label = str(candidate["kernel"])
    if label == "Linear":
        kernel_rank, degree = 0, 0
    elif label.startswith("Polynomial"):
        kernel_rank, degree = 1, int(candidate["degree"])
    else:
        kernel_rank, degree = 2, 0
    return (
        kernel_rank,
        degree,
        float(candidate["C"]),
        float(candidate.get("gamma", 0)),
    )


def render_report(
    *,
    data: pd.DataFrame,
    candidates: list[dict[str, float | int | str]],
    means: list[float],
    selected_index: int,
    output_path: Path,
) -> None:
    colors = {"Linear": "#236192", "Polynomial": "#d18427", "Radial": "#548b5b"}
    fig, axes = plt.subplots(
        3, 1, figsize=(3.0, 3.35), sharey=True, layout="constrained"
    )
    selected = candidates[selected_index]
    for candidate, error in zip(candidates, means, strict=True):
        label = str(candidate["kernel"])
        if label == "Linear":
            axis = axes[0]
            group = "Linear"
            group_value = None
        elif label.startswith("Polynomial"):
            axis = axes[1]
            group = f"Degree {candidate['degree']}"
            group_value = int(candidate["degree"])
        else:
            axis = axes[2]
            group = f"gamma={candidate['gamma']:g}"
            group_value = float(candidate["gamma"])
        if not any(item.get_label() == group for item in axis.lines):
            axis.plot([], [], color=colors[label.split(" ")[0]], label=group)
        axis.scatter(
            [float(candidate["C"])],
            [error],
            color=colors[label.split(" ")[0]],
            marker="o",
            s=22,
            zorder=3,
        )
        if candidate == selected:
            axis.scatter(
                [float(candidate["C"])],
                [error],
                facecolors="none",
                edgecolors="#a52a2a",
                linewidths=1.5,
                marker="o",
                s=70,
                label="Selected",
                zorder=4,
            )
    for axis, title, limits in zip(
        axes,
        ("Linear kernel", "Polynomial kernel", "Radial kernel"),
        ((0.008, 150), (0.08, 15), (0.08, 15)),
        strict=True,
    ):
        axis.set_xscale("log")
        axis.set_xlim(*limits)
        axis.set_ylim(0.2, max(0.4, max(means) + 0.02))
        axis.set_title(title, loc="left", fontsize=8, pad=2)
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(labelsize=7)
        axis.legend(frameon=False, fontsize=6.5, loc="best", ncol=3)
    axes[-1].set_xlabel("Cost C (log scale)", fontsize=7.5)
    fig.supylabel("Mean CV error (axis starts at 0.20)", fontsize=7.5)
    image = io.BytesIO()
    fig.savefig(image, format="svg")
    plt.close(fig)
    chart = base64.b64encode(image.getvalue()).decode("ascii")

    rows = []
    for index, (candidate, error) in enumerate(zip(candidates, means, strict=True)):
        kernel = str(candidate["kernel"])
        if kernel == "Linear":
            settings = f"linear; C={candidate['C']:g}"
        elif kernel.startswith("Polynomial"):
            settings = (
                f"polynomial; degree={candidate['degree']}, "
                f"C={candidate['C']:g}, gamma=1/9, coef0=1"
            )
        else:
            settings = (
                f"radial; C={candidate['C']:g}, "
                f"gamma={candidate['gamma']:g}"
            )
        selected = "Yes" if index == selected_index else ""
        rows.append(
            f"<tr><td>{candidate['short']}</td><td>{settings}</td>"
            f"<td>{error:.4f}</td><td>{selected}</td></tr>"
        )

    chosen = candidates[selected_index]
    chosen_kernel = str(chosen["kernel"])
    if chosen_kernel == "Linear":
        chosen_settings = f"linear, C={chosen['C']:g}"
    elif chosen_kernel.startswith("Polynomial"):
        chosen_settings = (
            f"polynomial, degree={chosen['degree']}, C={chosen['C']:g}, "
            "gamma=1/9, coef0=1"
        )
    else:
        chosen_settings = (
            f"radial, C={chosen['C']:g}, gamma={chosen['gamma']:g}"
        )
    class_counts = data["chd"].value_counts().sort_index()
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>SAheart SVM report</title>
<style>
@page {{ size: letter; margin: 0.30in; }}
* {{ box-sizing: border-box; }}
body {{ max-width: 8.5in; margin: 0 auto; color: #20252b;
  font: 11pt/1.12 Arial, sans-serif; }}
h1 {{ margin: 0 0 3pt; color: #193b56; font-size: 16pt; }}
h2 {{ margin: 5pt 0 3pt; color: #193b56; font-size: 11pt; }}
p {{ margin: 3pt 0; }}
.meta {{ font-size: 9.5pt; }}
.methods {{ font-size: 9.5pt; }}
table {{ width: 100%; border-collapse: collapse; font-size: 8.5pt; }}
th, td {{ padding: 1pt 4pt; border-bottom: 1px solid #d7dfe5; text-align: left; }}
th {{ background: #edf2f5; }}
td:nth-child(1), td:nth-child(3), td:nth-child(4) {{ text-align: center; }}
figure {{ margin: 2pt 0 0; }}
figure img {{ display: block; width: 100%; height: auto; }}
.columns {{ display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 12pt; }}
.result {{ margin-top: 5pt; padding: 5pt 8pt; background: #f2f6f8; }}
.small {{ font-size: 9pt; }}
@media screen {{ body {{ padding: 18px; }} }}
@media print {{ body {{ width: 100%; max-width: none; }} }}
</style>
</head>
<body>
<h1>SAheart: SVM kernel comparison</h1>
<p class="meta"><strong>Data:</strong> {len(data)} observations; response
  <code>chd</code> (0: {int(class_counts.loc[0])}, 1: {int(class_counts.loc[1])});
  no missing values. Predictors are eight numeric measures plus binary
  <code>famhist</code> (Absent=1, Present=2). SVM is suitable for this binary
  outcome and can represent nonlinear boundaries; differing predictor scales
  make fold-wise standardization important. Predictors: {", ".join(PREDICTORS)}.</p>
<p class="methods"><strong>Design:</strong> Stratified five-fold CV (seed {SEED});
  identical folds for all 20 candidates. Standardization is fit on each training
  fold only. Linear is the baseline; degrees 2-4 and radial kernels assess
  nonlinear boundaries. C uses a log-spaced grid; radial gamma is 0.01 or 0.1.
  Polynomial gamma=1/9 and coef0=1; other SVC settings are fixed at defaults
  (including equal class weights). Select the lowest mean fold misclassification
  rate; ties favor simpler settings. No separate test set is used.</p>
<div class="columns">
<section>
<h2>Candidate settings and results</h2>
<p class="small">Polynomial models fix gamma=1/9 and coef0=1. The radial grid varies
  C and gamma. C controls the margin/error tradeoff.</p>
<table>
<thead><tr><th>ID</th><th>Kernel settings</th><th>Mean CV error</th><th>Selected</th></tr></thead>
<tbody>{''.join(rows)}</tbody>
</table>
</section>
<section>
<h2>Cross-validation comparison</h2>
<figure><img alt="Mean five-fold CV misclassification rate plotted against cost by kernel and tuning group; selected setting circled"
  src="data:image/svg+xml;base64,{chart}"></figure>
</section>
</div>
<section class="result">
<strong>Preferred:</strong> {chosen_settings}. Mean five-fold CV
misclassification rate: <strong>{means[selected_index]:.4f}</strong>.
The selected pipeline was refit on all {len(data)} observations after selection; there is
no independent test-set performance estimate.
</section>
<p class="small"><strong>Interpretation and limits:</strong> CV supports comparison
within this prespecified grid, not a claim of external predictive performance.
The response is moderately imbalanced (302 no CHD; 160 CHD), so the overall error
rate should be read alongside class counts. The best setting may vary across
samples; the grid does not establish that one kernel is universally superior.</p>
<p class="small">The search used C={0.01, 0.1, 1, 10, 100} for linear;
C={0.1, 1, 10} for polynomial degrees 2-4; and C={0.1, 1, 10} crossed with
gamma={0.01, 0.1} for radial. All predictors were standardized fold-wise.</p>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent
    data_path = root / "data" / "saheart.csv"
    report_path = root / "SAheart_SVM_report.html"
    frame = pd.read_csv(data_path)
    expected = PREDICTORS + ["chd"]
    missing_columns = sorted(set(expected) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    if frame[expected].isna().any().any():
        raise ValueError("Selected data contain missing values.")
    if not set(frame["famhist"].unique()).issubset({"Absent", "Present"}):
        raise ValueError("Unexpected famhist levels.")
    frame["famhist"] = frame["famhist"].map({"Absent": 1, "Present": 2})
    if set(frame["chd"].unique()) != {0, 1}:
        raise ValueError("chd must contain both Homework 7 labels, 0 and 1.")

    x = frame[PREDICTORS].to_numpy(dtype=float)
    y = frame["chd"].to_numpy(dtype=int)
    candidates = build_candidates()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(cv.split(x, y))
    validation_counts = np.zeros(len(y), dtype=int)
    fold_errors: list[list[float]] = [[] for _ in candidates]

    for fit_indices, valid_indices in splits:
        validation_counts[valid_indices] += 1
        for index, candidate in enumerate(candidates):
            model = make_model(candidate)
            model.fit(x[fit_indices], y[fit_indices])
            predicted = model.predict(x[valid_indices])
            fold_errors[index].append(
                float(np.mean(predicted != y[valid_indices]))
            )

    if not np.all(validation_counts == 1):
        raise AssertionError("Validation folds do not partition the observations.")
    if any(len(errors) != 5 for errors in fold_errors):
        raise AssertionError("Every candidate must be scored on all five folds.")
    means = [float(np.mean(errors)) for errors in fold_errors]
    best_error = min(means)
    tied = [
        index for index, error in enumerate(means) if np.isclose(error, best_error)
    ]
    selected_index = min(tied, key=lambda index: selection_key(candidates[index]))

    final_model = make_model(candidates[selected_index])
    final_model.fit(x, y)
    render_report(
        data=frame,
        candidates=candidates,
        means=means,
        selected_index=selected_index,
        output_path=report_path,
    )
    print(f"Observations: {len(frame)}")
    print(f"Class counts: {frame['chd'].value_counts().sort_index().to_dict()}")
    print(f"Candidates: {len(candidates)}")
    for candidate, mean in zip(candidates, means, strict=True):
        print(f"{candidate['short']:<14} {mean:.6f}")
    print(f"Selected: {candidates[selected_index]}")
    print(f"Selected CV error: {means[selected_index]:.6f}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
