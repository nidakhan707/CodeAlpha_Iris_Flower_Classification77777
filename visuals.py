"""Reusable, consistently styled charts for the notebook, the report images and the app.

Every function returns a Matplotlib ``Figure`` so callers can show it (``st.pyplot``),
save it, or display it in a notebook.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone

from .config import ACCENT, FEATURES, SPECIES_COLORS, TARGET


def apply_theme() -> None:
    """One look for every chart."""
    sns.set_theme(style="whitegrid", context="notebook", font="DejaVu Sans")
    plt.rcParams.update({
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def _short(feature: str) -> str:
    return feature.replace(" (cm)", "")


def plot_class_balance(df: pd.DataFrame):
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bars = ax.bar(counts.index, counts.values, color=[SPECIES_COLORS[s] for s in counts.index])
    ax.bar_label(bars, padding=3)
    ax.set_title("Samples per species")
    ax.set_ylabel("Number of flowers")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.grid(axis="x", visible=False)
    return fig


def plot_pairplot(df: pd.DataFrame):
    grid = sns.pairplot(
        df, vars=FEATURES, hue=TARGET, palette=SPECIES_COLORS,
        diag_kind="kde", corner=True, plot_kws={"s": 35, "alpha": 0.8, "edgecolor": "white"},
    )
    for ax in grid.axes.flat:
        if ax is not None:
            ax.set_xlabel(_short(ax.get_xlabel()))
            ax.set_ylabel(_short(ax.get_ylabel()))
    grid.figure.suptitle("Pairwise relationships between measurements", y=1.02, fontweight="bold")
    return grid.figure


def plot_feature_distributions(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, feature in zip(axes.flat, FEATURES):
        sns.violinplot(
            data=df, x=TARGET, y=feature, hue=TARGET, palette=SPECIES_COLORS,
            inner="box", legend=False, ax=ax, order=sorted(SPECIES_COLORS),
        )
        ax.set_title(_short(feature).title())
        ax.set_xlabel("")
        ax.set_ylabel("cm")
    fig.suptitle("Feature distributions by species", fontweight="bold", y=1.0)
    fig.tight_layout()
    return fig


def plot_correlation(df: pd.DataFrame):
    corr = df[FEATURES].corr()
    labels = [_short(f) for f in FEATURES]
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="crest", vmin=-1, vmax=1, square=True,
        xticklabels=labels, yticklabels=labels, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax,
    )
    ax.set_title("Correlation between features")
    return fig


def plot_confusion_matrix(matrix, class_names, title="Confusion matrix (test set)"):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(
        np.asarray(matrix), annot=True, fmt="d", cmap="crest", cbar=False, square=True,
        xticklabels=class_names, yticklabels=class_names, linewidths=0.5, ax=ax,
    )
    ax.set_xlabel("Predicted species")
    ax.set_ylabel("Actual species")
    ax.set_title(title)
    return fig


def plot_model_comparison(table: pd.DataFrame):
    """Bar chart of cross-validation vs test accuracy for each model."""
    ordered = table.sort_values("CV accuracy")
    y = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(y + 0.2, ordered["CV accuracy"], height=0.4, color=ACCENT, label="Cross-validation (train)")
    ax.barh(y - 0.2, ordered["Test accuracy"], height=0.4, color="#E9A23B", label="Held-out test")
    ax.set_yticks(y, ordered["Model"])
    low = min(ordered["CV accuracy"].min(), ordered["Test accuracy"].min())
    ax.set_xlim(max(0.0, low - 0.05), 1.005)
    ax.set_xlabel("Accuracy")
    ax.set_title("Model comparison")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    ax.grid(axis="y", visible=False)
    return fig


def plot_permutation_importance(importance_df: pd.DataFrame):
    ordered = importance_df.sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(
        [_short(f) for f in ordered["feature"]], ordered["importance_mean"],
        xerr=ordered["importance_std"], color=ACCENT, capsize=3,
    )
    ax.set_xlabel("Drop in test accuracy when the feature is shuffled")
    ax.set_title("Permutation feature importance")
    ax.grid(axis="y", visible=False)
    return fig


def plot_petal_decision_boundary(df: pd.DataFrame, pipeline, point: dict | None = None):
    """Decision regions using only the two petal features (so they can be drawn in 2-D).

    The model is re-fitted on just these two columns for illustration; it is NOT the
    4-feature model used for predictions. An optional ``point`` (the user's flower) is
    drawn as a star.
    """
    cols = ["petal length (cm)", "petal width (cm)"]
    classes = sorted(SPECIES_COLORS)
    model = clone(pipeline)
    model.fit(df[cols], df[TARGET])

    pad = 0.4
    x_min, x_max = df[cols[0]].min() - pad, df[cols[0]].max() + pad
    y_min, y_max = df[cols[1]].min() - pad, df[cols[1]].max() + pad
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
    grid = pd.DataFrame({cols[0]: xx.ravel(), cols[1]: yy.ravel()})
    zz = pd.Series(model.predict(grid)).map({c: i for i, c in enumerate(classes)}).to_numpy().reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.grid(False)  # gridlines on top of coloured regions are just noise
    ax.contourf(xx, yy, zz, levels=np.arange(-0.5, len(classes), 1),
                colors=[SPECIES_COLORS[c] for c in classes], alpha=0.18)
    for species in classes:
        subset = df[df[TARGET] == species]
        ax.scatter(subset[cols[0]], subset[cols[1]], s=38, color=SPECIES_COLORS[species],
                   edgecolor="white", linewidth=0.6, label=species)
    if point is not None:
        ax.scatter(point[cols[0]], point[cols[1]], marker="*", s=420, color="#E63946",
                   edgecolor="black", linewidth=1.0, label="Your flower", zorder=5)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.set_title("Decision regions (petal measurements only)")
    ax.legend(frameon=False)
    return fig
