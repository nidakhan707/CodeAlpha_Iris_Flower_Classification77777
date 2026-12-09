"""Command-line entry point.

Usage (from the repository root):

    python -m src.train

Runs the full experiment, prints the comparison table, and writes:
    data/iris.csv, models/best_model.joblib, models/metrics.json, images/*.png
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402

from . import visuals  # noqa: E402
from .config import IMAGES_DIR  # noqa: E402
from .data import data_quality_report, export_csv, load_iris_dataframe  # noqa: E402
from .modeling import comparison_table, train_and_save  # noqa: E402


def save_figure(fig, name: str) -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES_DIR / name)
    plt.close(fig)


def main() -> None:
    visuals.apply_theme()
    df = load_iris_dataframe()
    export_csv(df)
    print("Data quality:", data_quality_report(df))

    bundle, metrics, experiment = train_and_save(df)
    table = comparison_table(experiment)
    print("\nModel comparison (best first):")
    print(table.round(4).to_string(index=False))
    print(f"\nSelected model: {metrics['best_model']}")

    best = experiment["best"]
    # EDA + evaluation figures used in the README
    save_figure(visuals.plot_class_balance(df), "01_class_balance.png")
    save_figure(visuals.plot_pairplot(df), "02_pairplot.png")
    save_figure(visuals.plot_feature_distributions(df), "03_feature_distributions.png")
    save_figure(visuals.plot_correlation(df), "04_correlation_heatmap.png")
    save_figure(visuals.plot_model_comparison(table), "05_model_comparison.png")
    save_figure(
        visuals.plot_confusion_matrix(best.confusion, experiment["class_names"],
                                      f"{best.name}: confusion matrix (test set)"),
        "06_confusion_matrix.png",
    )
    save_figure(visuals.plot_permutation_importance(experiment["importance"]), "07_feature_importance.png")
    save_figure(
        visuals.plot_petal_decision_boundary(df, best.search.best_estimator_), "08_decision_boundary.png"
    )
    print(f"\nSaved model, metrics and figures. Images in: {IMAGES_DIR}")


if __name__ == "__main__":
    main()
