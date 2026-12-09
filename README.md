# 🌸 Iris Flower Classification with Machine Learning

> **CodeAlpha Data Science Internship · Task 1 · by Nida Khan**
> Predict the species of an iris flower from four measurements, compare six classification algorithms with cross-validation, and serve the best model in an interactive Streamlit app.

**GitHub description (one line):** *Iris species classifier: EDA, six tuned scikit-learn models compared with cross-validation, honest hold-out evaluation, and a Streamlit prediction app.*

**Suggested GitHub topics:** `machine-learning` `classification` `scikit-learn` `iris-dataset` `streamlit` `data-science` `python` `jupyter-notebook` `data-visualization` `seaborn` `codealpha` `internship-project`

---

## 1. Project overview
This project builds an end-to-end classification workflow: data inspection, exploratory analysis, model comparison, evaluation, interpretation and deployment as a small web app. The emphasis is on *correct methodology* (no data leakage, model chosen without peeking at the test set, honest reporting of uncertainty) rather than just a high accuracy number.

## 2. Problem statement
Given the sepal length, sepal width, petal length and petal width (in cm) of an iris flower, predict whether it is **Iris setosa**, **Iris versicolor** or **Iris virginica**. This is a *multi-class supervised classification* problem.

## 3. Objectives
- Meet the CodeAlpha Task 1 requirements: use scikit-learn, train and test a classifier, evaluate its accuracy and performance, and demonstrate understanding of classification.
- Explore the data and visualise how the species differ.
- Compare at least three algorithms fairly and select the best using evidence.
- Evaluate with accuracy, precision, recall, F1-score and confusion matrices.
- Explain what the model relies on (feature importance, decision regions).
- Provide a Streamlit interface where a user enters measurements and receives a predicted species.

## 4. Dataset
| | |
|---|---|
| **Name** | Iris dataset (Fisher, 1936) |
| **Source** | Bundled with scikit-learn (`sklearn.datasets.load_iris`); no download or internet needed. The same classic data is also hosted by the UCI Machine Learning Repository. |
| **Size** | 150 flowers, 50 per species (perfectly balanced) |
| **Features** | `sepal length (cm)`, `sepal width (cm)`, `petal length (cm)`, `petal width (cm)` (all numeric) |
| **Target** | `species`: setosa, versicolor, virginica |
| **Quality** | 0 missing values. 1 exact duplicate row (a genuine repeated measurement; kept, see notebook). |

A CSV copy is written to `data/iris.csv` by `python -m src.train`.

## 5. Technologies
Python · NumPy · pandas · scikit-learn · Matplotlib · Seaborn · Streamlit · Jupyter Notebook · pytest

## 6. Project architecture
```
CodeAlpha_Iris_Flower_Classification/
├── app.py                      # Streamlit application
├── requirements.txt            # runtime dependencies
├── requirements-dev.txt        # + Jupyter and pytest
├── README.md
├── .gitignore
├── .streamlit/config.toml      # app theme
├── data/
│   └── iris.csv                # copy of the dataset (generated)
├── notebooks/
│   └── 01_iris_classification.ipynb   # step-by-step analysis with outputs
├── src/
│   ├── config.py               # paths, constants, colours
│   ├── data.py                 # loading + data-quality report
│   ├── modeling.py             # split, six models, tuning, selection, saving
│   ├── visuals.py              # all charts (shared by notebook, app, report)
│   └── train.py                # command-line entry point
├── models/
│   └── metrics.json            # results of the last training run
├── images/                     # charts and app screenshots
├── tests/test_pipeline.py      # 11 automated checks
└── docs/
    ├── TEACHING_GUIDE.md       # code walkthrough, concepts, presenting to your supervisor
    ├── VIVA_QA.md              # 27 interview / viva questions with answers
    └── LINKEDIN_KIT.md         # post, video script, interview prep
```

## 7. Installation
Requires **Python 3.10+** (developed and tested on 3.13).

```bash
git clone https://github.com/nidakhan707/CodeAlpha_Iris_Flower_Classification.git
cd CodeAlpha_Iris_Flower_Classification

python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## 8. How to run
```bash
# 1) Train, compare models and regenerate charts (about 10 seconds)
python -m src.train

# 2) Launch the app
streamlit run app.py          # opens http://localhost:8501

# 3) Optional: notebook and tests
pip install -r requirements-dev.txt
jupyter notebook notebooks/01_iris_classification.ipynb
pytest -q
```
If you skip step 1, the app trains the model automatically the first time it starts.

## 9. Methodology
1. **Inspect** shape, types, missing values, duplicates, class balance.
2. **Explore** with class-balance, pair plot, per-species distributions, correlation heat-map and ANOVA F-statistics.
3. **Split** 80 / 20, *stratified* by species (120 train / 30 test), `random_state=42`. The test set is used once, at the end.
4. **Model** six algorithms: Logistic Regression, Gaussian Naive Bayes, K-Nearest Neighbors, Support Vector Machine (RBF), Decision Tree, Random Forest. Scale-sensitive models include a `StandardScaler` *inside* a `Pipeline` to prevent data leakage.
5. **Tune** each model with `GridSearchCV` and stratified 5-fold cross-validation on the training set only.
6. **Select** the model with the best cross-validation accuracy (ties broken by macro-F1, then simplicity). The test set plays no part in selection.
7. **Evaluate** the selected model once on the test set: accuracy, precision, recall, F1, confusion matrix.
8. **Interpret** with permutation importance and 2-D decision regions.
9. **Deploy** the model in a Streamlit app that reads its numbers from the saved metrics.

## 10. Results and evaluation
Results of the run documented here (`random_state=42`, scikit-learn 1.9.1; reproduce with `python -m src.train`). Models are ranked by cross-validation accuracy on the 120 training flowers.

| Rank | Model | CV accuracy (± std) | Test accuracy | Test macro-F1 |
|---:|---|---|---:|---:|
| 1 | **Support Vector Machine** | **0.975 ± 0.020** | 0.967 | 0.967 |
| 2 | K-Nearest Neighbors | 0.967 ± 0.017 | 0.933 | 0.933 |
| 3 | Logistic Regression | 0.967 ± 0.031 | 1.000 | 1.000 |
| 4 | Decision Tree | 0.958 ± 0.026 | 0.967 | 0.967 |
| 5 | Random Forest | 0.958 ± 0.026 | 0.967 | 0.967 |
| 6 | Gaussian Naive Bayes | 0.950 ± 0.017 | 0.967 | 0.967 |

**Selected model: Support Vector Machine** (best parameters `C=1`, `gamma=0.1`, with sigmoid probability calibration).

Test-set performance of the selected model (30 flowers):

| Species | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| setosa | 1.000 | 1.000 | 1.000 | 10 |
| versicolor | 1.000 | 0.900 | 0.947 | 10 |
| virginica | 0.909 | 1.000 | 0.952 | 10 |
| **macro avg** | **0.970** | **0.967** | **0.967** | 30 |

Overall test accuracy **96.7 %** (29 of 30 correct). The single error was one versicolor predicted as virginica.

> ### ⚠️ Reading these numbers honestly
> Logistic Regression scored 100 % on the test set, higher than the selected SVM. It was **not** chosen because selecting a model by its test score would tune the choice to those particular 30 flowers and make the test result over-optimistic. One test flower equals 3.3 percentage points, and the gap between the top three models' cross-validation scores (0.8 points) is smaller than their standard deviations (1.7 to 3.1 points). In practice, **the top models cannot be reliably told apart on this dataset** (no formal significance test was run). The SVM was selected by a rule fixed in advance.

![Model comparison](images/05_model_comparison.png)
![Confusion matrix](images/06_confusion_matrix.png)

**Feature importance** (permutation importance on the test set): petal width (0.302 ± 0.076) and petal length (0.225 ± 0.073) dominate; sepal width contributes little (0.051 ± 0.040); sepal length is about zero (-0.008 ± 0.024). This agrees with the ANOVA F-statistics from the EDA (petal length 1180, petal width 960, sepal length 119, sepal width 49).

![Feature importance](images/07_feature_importance.png)

## 11. Screenshots
| Prediction | Data explorer |
|---|---|
| ![Prediction tab](images/app_01_prediction.png) | ![Explore tab](images/app_02_explore.png) |

![Model performance tab](images/app_03_performance.png)

More charts: [class balance](images/01_class_balance.png) · [pair plot](images/02_pairplot.png) · [distributions](images/03_feature_distributions.png) · [correlation](images/04_correlation_heatmap.png) · [decision regions](images/08_decision_boundary.png)

## 12. Key findings
- **Petal measurements carry almost all the signal.** Petal length and width separate the species far better than sepal measurements, both in EDA and in the trained model.
- **Setosa is perfectly separable.** Every model classified all setosa test flowers correctly. Confusion happens only between versicolor and virginica, whose petal measurements overlap.
- **Many models perform similarly** (cross-validation accuracy 95-97.5 %). Model choice matters less than a clean evaluation procedure on a problem this easy.
- **Evaluation design matters.** With 30 test flowers, a single flower moves accuracy by 3.3 points, so a ranking by test score alone would be misleading.

## 13. Limitations
- Only 150 flowers and a 30-flower test set: all estimates carry substantial uncertainty.
- Only three species; the model must pick one and cannot answer "none of these". Inputs far outside the training range get an extrapolated, less reliable answer (the app warns about this).
- A clean, idealised teaching dataset: results here do not transfer to messy real-world data.
- Hyper-parameters were tuned with the same cross-validation used for model ranking, so the CV scores are slightly optimistic (nested cross-validation would remove this).
- The 2-D decision-region plot re-fits the model on two features for visualisation; it is not the deployed 4-feature model.

## 14. Future improvements
- Nested or repeated cross-validation with confidence intervals for a statistically grounded model comparison.
- Out-of-distribution detection so unusual measurements are flagged more rigorously.
- Calibration analysis of predicted probabilities.
- A larger, harder dataset (e.g. more flower species) to separate algorithm quality.
- Containerise with Docker and deploy on Streamlit Community Cloud.

## 15. Compatibility
Tested in two separate environments on Python 3.13:

| | pandas | numpy | scikit-learn | matplotlib | seaborn | streamlit |
|---|---|---|---|---|---|---|
| Latest tested | 3.0.5 | 2.5.3 | 1.9.1 | 3.11.2 | 0.13.2 | 1.68.0 |
| Oldest tested (the lower bounds in `requirements.txt`) | 2.2.3 | 2.1.3 | 1.6.1 | 3.9.4 | 0.13.2 | 1.45.1 |

In both environments the 11 tests pass, training selects the same model with the same scores, and the app runs without errors. Note that `SVC(probability=True)` is deprecated in scikit-learn 1.9, so probabilities come from `CalibratedClassifierCV`, which works on all tested versions.

## 16. Learning materials
See [`docs/TEACHING_GUIDE.md`](docs/TEACHING_GUIDE.md), [`docs/VIVA_QA.md`](docs/VIVA_QA.md) and [`docs/LINKEDIN_KIT.md`](docs/LINKEDIN_KIT.md).

## References
- Fisher, R. A. (1936). *The use of multiple measurements in taxonomic problems.* Annals of Eugenics, 7(2), 179-188.
- Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12, 2825-2830.
