"""Iris Flower Classifier: interactive Streamlit app.

Run with:  streamlit run app.py

The app loads the trained model and metrics produced by ``python -m src.train``.
If they are missing (or were created with a different scikit-learn version) it
trains them automatically on first launch, which takes a few seconds.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src import visuals
from src.config import ACCENT, FEATURES, SPECIES_COLORS, TARGET
from src.data import data_quality_report, load_iris_dataframe, species_profiles
from src.modeling import load_artifacts, metrics_table, predict_one, train_and_save

st.set_page_config(
    page_title="Iris Flower Classifier",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)
visuals.apply_theme()

# --------------------------------------------------------------------------------------
# Styling (small, self-contained CSS: no dependence on Streamlit's internal class names)
# --------------------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
      .hero {{
        background: linear-gradient(120deg, {ACCENT} 0%, #2A9D8F 100%);
        color: #fff; padding: 1.6rem 1.8rem; border-radius: 16px; margin-bottom: 1.2rem;
      }}
      .hero h1 {{ margin: 0 0 .25rem 0; font-size: 2rem; color: #fff; }}
      .hero p  {{ margin: 0; opacity: .92; font-size: 1.02rem; }}
      .card {{
        border: 1px solid #E1E7EA; border-radius: 14px; padding: 1.1rem 1.3rem;
        background: #FAFCFC; margin-bottom: .8rem;
      }}
      .pred-label {{ font-size: 2.2rem; font-weight: 700; line-height: 1.1; text-transform: capitalize; }}
      .pred-sub   {{ color: #5B6B73; font-size: .95rem; margin-top: .2rem; }}
      .bar-row    {{ display: flex; align-items: center; margin: .35rem 0; font-size: .95rem; }}
      .bar-name   {{ width: 100px; text-transform: capitalize; }}
      .bar-track  {{ flex: 1; background: #E9EEF0; border-radius: 8px; height: 14px; overflow: hidden; }}
      .bar-fill   {{ height: 100%; border-radius: 8px; }}
      .bar-pct    {{ width: 60px; text-align: right; font-variant-numeric: tabular-nums; }}
      .small-note {{ color: #5B6B73; font-size: .85rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------------------
# Data and model loading (cached so they are computed once per server process)
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_data() -> pd.DataFrame:
    return load_iris_dataframe()


@st.cache_resource(show_spinner="Preparing the model (first launch only)...")
def get_artifacts():
    loaded = load_artifacts()
    if loaded is not None:
        return loaded
    bundle, metrics, _ = train_and_save(get_data())
    return bundle, metrics


df = get_data()
bundle, metrics = get_artifacts()
profiles = species_profiles(df)
KEYS = {f: "in_" + f.replace(" (cm)", "").replace(" ", "_") for f in FEATURES}


# --------------------------------------------------------------------------------------
# Sidebar: flower measurements
# --------------------------------------------------------------------------------------
def slider_bounds(feature: str) -> tuple[float, float]:
    """Slider range = observed range with some head-room (so users can test unusual values)."""
    low = float(bundle["feature_min"][feature])
    high = float(bundle["feature_max"][feature])
    return max(0.1, round(low - 0.5, 1)), round(high + 1.0, 1)


for feature in FEATURES:  # default every slider to the dataset median
    st.session_state.setdefault(KEYS[feature], round(float(df[feature].median()), 1))


CUSTOM = "Custom measurements"
st.session_state.setdefault("preset_choice", CUSTOM)


def apply_preset() -> None:
    """Copy the chosen species' median measurements into the sliders."""
    choice = st.session_state["preset_choice"]
    if choice == CUSTOM:
        return
    for feature in FEATURES:
        st.session_state[KEYS[feature]] = round(float(profiles.loc[choice.lower(), feature]), 1)


def mark_custom() -> None:
    """Moving a slider by hand means the values are no longer a preset."""
    st.session_state["preset_choice"] = CUSTOM


with st.sidebar:
    st.header("Your flower")
    st.caption("Enter the measurements in centimetres, or start from a typical example.")
    st.selectbox(
        "Start from",
        [CUSTOM] + [s.title() for s in sorted(SPECIES_COLORS)],
        key="preset_choice",
        on_change=apply_preset,
    )

    measurements = {}
    for feature in FEATURES:
        low, high = slider_bounds(feature)
        measurements[feature] = st.slider(
            feature.replace(" (cm)", "").title() + " (cm)",
            min_value=low, max_value=high, step=0.1, key=KEYS[feature], on_change=mark_custom,
        )
    st.divider()
    st.markdown(
        "<span class='small-note'>Presets use the median measurements of each species "
        "in the dataset.</span>",
        unsafe_allow_html=True,
    )

label, proba = predict_one(bundle, measurements)

# --------------------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1>🌸 Iris Flower Classifier</h1>
      <p>Enter four flower measurements and a machine-learning model predicts which of three
      iris species it is: <b>setosa</b>, <b>versicolor</b> or <b>virginica</b>.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_predict, tab_explore, tab_perf, tab_about = st.tabs(
    ["🔮 Prediction", "📊 Explore the data", "🏆 Model performance", "📘 How it works"]
)

# --------------------------------------------------------------------------------------
# Tab 1: prediction
# --------------------------------------------------------------------------------------
with tab_predict:
    left, right = st.columns([1, 1.15], gap="large")

    with left:
        color = SPECIES_COLORS.get(label, ACCENT)
        top_prob = proba.get(label)
        confidence_text = f"Model confidence: {top_prob:.1%}" if top_prob is not None else ""
        st.markdown(
            f"""
            <div class="card">
              <div class="small-note">Predicted species</div>
              <div class="pred-label" style="color:{color}">Iris {label}</div>
              <div class="pred-sub">{confidence_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if proba:
            rows = ""
            for species, p in sorted(proba.items(), key=lambda kv: -kv[1]):
                rows += (
                    f"<div class='bar-row'><span class='bar-name'>{species}</span>"
                    f"<div class='bar-track'><div class='bar-fill' style='width:{p * 100:.1f}%;"
                    f"background:{SPECIES_COLORS.get(species, ACCENT)}'></div></div>"
                    f"<span class='bar-pct'>{p:.1%}</span></div>"
                )
            st.markdown(f"<div class='card'><b>Probability by species</b>{rows}</div>", unsafe_allow_html=True)

            ordered = sorted(proba.items(), key=lambda kv: -kv[1])
            if len(ordered) > 1 and ordered[0][1] < 0.75:
                st.warning(
                    f"Borderline case: the model is torn between **{ordered[0][0]}** and "
                    f"**{ordered[1][0]}**. Treat this prediction with caution."
                )

        outside = [
            f.replace(" (cm)", "") for f in FEATURES
            if not bundle["feature_min"][f] <= measurements[f] <= bundle["feature_max"][f]
        ]
        if outside:
            st.info(
                "These values are outside the range seen in the training data: "
                f"**{', '.join(outside)}**. The model can only choose among the three known "
                "species, so extrapolated predictions are less reliable."
            )

        st.markdown(
            "<span class='small-note'>Model in use: <b>"
            f"{bundle['model_name']}</b> (chosen by cross-validation; see the Model performance tab).</span>",
            unsafe_allow_html=True,
        )

    with right:
        fig = visuals.plot_petal_decision_boundary(df, bundle["pipeline"], point=measurements)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "The star is your flower. Colours show where a model trained on petal length and petal "
            "width alone would predict each species (an illustration; the real prediction uses all four measurements)."
        )

# --------------------------------------------------------------------------------------
# Tab 2: data exploration
# --------------------------------------------------------------------------------------
with tab_explore:
    quality = data_quality_report(df)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Flowers", quality["rows"])
    m2.metric("Measurements per flower", len(FEATURES))
    m3.metric("Missing values", quality["missing_values"])
    m4.metric("Duplicate rows", quality["duplicate_rows"])
    st.caption(
        "Source: Fisher's 1936 Iris dataset, as bundled with scikit-learn. "
        "Species counts: " + ", ".join(f"{k} {v}" for k, v in quality["class_counts"].items()) + "."
    )

    species_filter = st.multiselect(
        "Species to show", sorted(SPECIES_COLORS), default=sorted(SPECIES_COLORS)
    )
    view = df[df[TARGET].isin(species_filter)]

    c1, c2 = st.columns(2, gap="large")
    with c1:
        x_feature = st.selectbox("X axis", FEATURES, index=2)
        y_feature = st.selectbox("Y axis", FEATURES, index=3)
        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        sns.scatterplot(
            data=view, x=x_feature, y=y_feature, hue=TARGET, palette=SPECIES_COLORS,
            s=55, edgecolor="white", ax=ax, hue_order=sorted(SPECIES_COLORS),
        )
        ax.scatter(measurements[x_feature], measurements[y_feature], marker="*", s=380,
                   color="#E63946", edgecolor="black", zorder=5, label="Your flower")
        ax.legend(frameon=False)
        ax.set_title("Two measurements, coloured by species")
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        feature = st.selectbox("Distribution of", FEATURES, index=2)
        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        sns.histplot(
            data=view, x=feature, hue=TARGET, palette=SPECIES_COLORS, kde=True,
            element="step", ax=ax, hue_order=sorted(SPECIES_COLORS),
        )
        ax.axvline(measurements[feature], color="#E63946", linestyle="--", label="Your flower")
        ax.set_title(f"{feature.replace(' (cm)', '').title()}: distribution by species")
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("Summary statistics by species"):
        st.dataframe(df.groupby(TARGET)[FEATURES].describe().T.round(2))
    with st.expander("Browse the raw data"):
        st.dataframe(view, hide_index=True)

# --------------------------------------------------------------------------------------
# Tab 3: model performance (all numbers come from metrics.json created by training)
# --------------------------------------------------------------------------------------
with tab_perf:
    best = metrics["models"][0]  # models are saved best-first
    class_names = metrics["class_names"]
    n_test = metrics["split"]["test_size"]

    st.subheader(f"Selected model: {best['name']}")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Test accuracy", f"{best['test_accuracy']:.1%}")
    p2.metric("Precision (macro)", f"{best['test_precision_macro']:.1%}")
    p3.metric("Recall (macro)", f"{best['test_recall_macro']:.1%}")
    p4.metric("F1-score (macro)", f"{best['test_f1_macro']:.1%}")
    st.caption(
        f"Measured on {n_test} flowers the model never saw during training or tuning. "
        f"With a test set this small, one flower is worth {1 / n_test:.1%} of accuracy, "
        f"so differences between models of a flower or two are not meaningful."
    )

    table = metrics_table(metrics["models"])
    left, right = st.columns(2, gap="large")
    with left:
        fig = visuals.plot_model_comparison(table)
        st.pyplot(fig)
        plt.close(fig)
    with right:
        fig = visuals.plot_confusion_matrix(best["confusion_matrix"], class_names,
                                            f"{best['name']}: confusion matrix (test set)")
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("**All candidate models** (ranked by cross-validation accuracy on the training data)")
    st.dataframe(
        table.style.format({c: "{:.3f}" for c in table.columns if c not in ("Rank", "Model")}),
        hide_index=True,
    )

    st.markdown("**Per-species results for the selected model**")
    report = pd.DataFrame(best["classification_report"]).T.loc[class_names + ["macro avg"]]
    st.dataframe(report[["precision", "recall", "f1-score", "support"]].round(3))

    st.markdown("**Which measurements matter most?**")
    importance_df = pd.DataFrame(metrics["permutation_importance"])
    fig = visuals.plot_permutation_importance(importance_df)
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "Permutation importance: how much test accuracy drops when one measurement is randomly "
        "shuffled. Bars near zero (or slightly negative) mean the model barely relies on that feature."
    )
    st.caption("Selection rule: " + metrics["selection_rule"] + ".")

# --------------------------------------------------------------------------------------
# Tab 4: explanations for non-technical users
# --------------------------------------------------------------------------------------
with tab_about:
    st.markdown(
        """
        ### What is happening here?
        This is a **classification** problem: given measurements (the *features*), choose one
        category (the *label*). The model learned from 150 flowers whose species was already known.

        ### How was the model chosen?
        1. **Hold back a test set.** 20 % of the flowers are locked away and used once, at the very end.
        2. **Compare six algorithms** (logistic regression, Naive Bayes, k-nearest neighbours,
           support vector machine, decision tree, random forest).
        3. **Tune each one** with 5-fold cross-validation on the remaining flowers.
        4. **Pick the winner using cross-validation**, not the test set, so the final test stays an honest check.

        ### How to read the metrics
        - **Accuracy**: share of flowers classified correctly.
        - **Precision**: when the model says "virginica", how often is it right?
        - **Recall**: of all real virginica flowers, how many did the model find?
        - **F1-score**: a single number balancing precision and recall.
        - **Confusion matrix**: a table of actual vs predicted species. Anything off the diagonal is a mistake.

        ### Limitations to keep in mind
        - Only three species, and only 150 flowers. The model cannot say "none of these".
        - Setosa is easy to separate; versicolor and virginica overlap slightly, which is where mistakes happen.
        - This is a teaching dataset. Real-world classification needs more data and more careful validation.
        """
    )
