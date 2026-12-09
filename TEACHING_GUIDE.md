# Teaching Guide: understand every part of this project

Read this before presenting. Goal: you can explain *what* each piece does and *why* it was done that way.

---

## 1. The big picture in one paragraph
We have 150 flowers whose species we already know. For each we have four measurements. We let several algorithms *learn* the link between measurements and species from most of the flowers (the **training set**), tune them, pick the best, and then test it **once** on flowers it has never seen (the **test set**). That final test tells us how well it will do on new flowers. This is **supervised, multi-class classification**: *supervised* because the correct answers are known, *multi-class* because there are three possible answers.

## 2. Why each library is used
| Library | Role in this project |
|---|---|
| **NumPy** | Fast numeric arrays; the foundation everything else is built on (confusion matrices, meshgrids for the decision regions). |
| **pandas** | Tables (DataFrames) for loading, inspecting, grouping and describing the data. |
| **scikit-learn** | The machine-learning toolkit: the dataset, models, pipelines, cross-validation, grid search, metrics, permutation importance. |
| **Matplotlib** | The drawing engine for all charts. |
| **Seaborn** | Statistical charts on top of Matplotlib (pair plot, violin plot, heat-map) with good default styling. |
| **Streamlit** | Turns a Python script into an interactive web app with sliders and tabs, no HTML/JavaScript needed. |
| **Jupyter** | The notebook: code, charts and explanations in one readable document. |
| **joblib** | Saves the trained model to disk (it comes with scikit-learn). |
| **pytest** | Automatically checks that the code still behaves correctly. |

## 3. Code walkthrough, file by file

### `src/config.py`: one place for settings
Paths, the random seed (`RANDOM_STATE = 42`), test size (20 %), number of CV folds (5), feature names and species colours. Putting these in one file means the notebook, the script and the app can never disagree. A **random seed** makes "random" steps repeatable so your results match mine.

### `src/data.py`: loading and inspecting
- `load_iris_dataframe()` loads the dataset from scikit-learn and converts the numeric class codes (0, 1, 2) to species names, so charts and predictions are readable.
- `data_quality_report()` counts rows, missing values, duplicates and class sizes **from the data itself**. Nothing is typed in by hand.

### `src/modeling.py`: the heart of the project
1. **`split_data`** uses `train_test_split(..., stratify=y)`. *Stratify* means each species has the same share in train and test (here 40 train / 10 test per species), so the test is not accidentally missing a species.
2. **`candidate_models`** defines six algorithms, each with a small grid of settings to try. Scale-sensitive models are wrapped in a `Pipeline([StandardScaler, model])`.
   *Why inside a pipeline?* Scaling uses the mean and standard deviation of the data. If you scale **before** splitting, information from the test flowers leaks into training. Inside a pipeline, scaling is re-learned from only the training part of every cross-validation fold. This is called preventing **data leakage**.
3. **`tune_and_evaluate`** runs `GridSearchCV`: it tries every combination of settings, scores each with stratified 5-fold cross-validation (split the training data into 5 parts, train on 4, validate on 1, rotate, average), keeps the best combination, refits on all training data, then measures test performance.
4. **`run_experiment`** loops over all six models, **ranks them by cross-validation accuracy** (ties: macro-F1, then simplicity) and computes permutation importance for the winner.
5. **`save_artifacts` / `load_artifacts`** write and read the model (`joblib`) and a `metrics.json` file. The loader refuses a model saved with a different scikit-learn version and the app retrains instead, which avoids subtle pickle-compatibility bugs.
6. **`predict_one`** turns four numbers into a species and class probabilities.

### `src/visuals.py`: all charts
Each function returns a Matplotlib figure, so the notebook, the saved README images and the app reuse exactly the same code and colours.

### `src/train.py`: the command-line runner
`python -m src.train` runs everything and prints the model-comparison table. The `-m` flag runs it as part of the `src` package so that imports work.

### `app.py`: the Streamlit app
- `st.set_page_config` sets the page title and layout (must be the first Streamlit call).
- `@st.cache_data` / `@st.cache_resource` load the data and model **once** instead of on every click. (Streamlit re-runs the whole script whenever a widget changes.)
- The **sidebar** holds the sliders. Their ranges come from the data's min and max plus head-room.
- `predict_one` is called on every change, and the result is shown as a card with probability bars.
- If an input is outside the range seen in training, the app warns that the prediction is an extrapolation.
- The **Model performance** tab reads `metrics.json`; no accuracy figure is hard-coded anywhere.

## 4. The six algorithms in plain language
| Algorithm | Idea | Good to know |
|---|---|---|
| **Logistic Regression** | Draws straight boundaries between classes and converts distance from the boundary into probabilities. | Simple, fast, interpretable. Despite the name it is a classifier. |
| **Gaussian Naive Bayes** | Uses Bayes' rule: how likely is this measurement pattern for each species? "Naive" = it assumes features are independent given the species. | Very fast; the independence assumption is violated here (petal length and width are correlated at 0.96) yet it still does well. |
| **K-Nearest Neighbors** | Look at the *k* most similar flowers and take a vote. | No real training step; sensitive to feature scale, hence the scaler. |
| **Support Vector Machine (RBF)** | Finds the boundary with the widest margin between classes; the RBF kernel lets the boundary curve. `C` = how strictly to avoid mistakes, `gamma` = how far each flower's influence reaches. | Chosen here by cross-validation. Needs scaling. |
| **Decision Tree** | A flowchart of yes/no questions ("petal width < 0.8?"). | Easy to read; can overfit if allowed to grow too deep (`max_depth` limits this). |
| **Random Forest** | Many different trees, each trained on a random sample of flowers and features, then they vote. | Reduces a single tree's overfitting. |

**Parameters vs hyper-parameters:** *parameters* are learned from data (e.g. a tree's split points); *hyper-parameters* are chosen by you before training (e.g. `max_depth`, `C`). Grid search tunes hyper-parameters.

## 5. Evaluation metrics, with the real numbers
The selected model's confusion matrix on the 30 test flowers (rows = actual, columns = predicted):

```
              setosa  versicolor  virginica
setosa          10         0          0
versicolor       0         9          1
virginica        0         0         10
```
- **Accuracy** = correct / total = (10 + 9 + 10) / 30 = **0.967**.
- **Precision for virginica** = of 11 flowers *predicted* virginica, 10 were right = 10/11 = **0.909**. (The wrong one was the versicolor.)
- **Recall for versicolor** = of 10 *actual* versicolor, 9 were found = **0.900**.
- **F1** = harmonic mean of precision and recall; low if either is low.
- **Macro average** = simple average over the three species (treats each species equally). **Weighted average** weights by class size (identical here because classes are equal).

*When is accuracy misleading?* When classes are very unbalanced (99 % of emails are not spam, so "always say not spam" is 99 % accurate). Here the classes are balanced, but we still report per-class metrics.

## 6. The visualisations and what they show
| Chart | What to say about it |
|---|---|
| **Class balance bar chart** | 50 flowers per species. Balanced, so no special handling is needed. |
| **Pair plot** | Every pair of features. *Setosa* forms its own cluster; *versicolor* and *virginica* touch. The petal panels separate the species best. |
| **Violin plots** | Distribution of each feature by species. Little overlap = a useful feature. |
| **Correlation heat-map** | Petal length and petal width are strongly correlated (0.96). |
| **Model comparison bars** | Cross-validation accuracy (used for choosing) vs test accuracy (final check) for each model. |
| **Confusion matrix** | Where the model makes mistakes. Only one error, versicolor mistaken for virginica. |
| **Permutation importance** | Shuffle one feature, see how much accuracy drops. Petal width and length matter most. |
| **Decision regions** | The coloured areas show what the model would predict at each petal length/width. The star in the app is the user's flower. |

## 7. Important findings (all from the actual run)
1. Petal width and petal length are by far the most informative features (ANOVA F: 960 and 1180 vs 49 and 119 for the sepal features; permutation importance agrees).
2. Setosa is perfectly separable; all errors involve versicolor/virginica.
3. Six very different algorithms reach 95-97.5 % cross-validation accuracy, so on this dataset the choice of algorithm matters little.
4. The SVM was selected using cross-validation; Logistic Regression scored higher on the 30 test flowers but that is not a valid reason to choose it (see the viva questions).

## 8. How to present this to your internship supervisor (about 2 minutes)
> "My task was to classify iris flowers into three species from four measurements using scikit-learn. I started by checking the data quality, which showed 150 balanced samples with no missing values, and explored it visually. The charts showed that petal measurements separate the species well, with setosa completely separate and versicolor and virginica slightly overlapping.
>
> I held back 20 % of the data as a test set before any modelling, so my final evaluation would be honest. I compared six algorithms (logistic regression, Naive Bayes, KNN, SVM, decision tree and random forest), tuning each with 5-fold cross-validation, and chose the best by cross-validation score rather than test score. That gave a Support Vector Machine with about 97.5 % cross-validation accuracy and 96.7 % accuracy on the test set, where it made just one mistake, confusing a versicolor with a virginica.
>
> I'm careful about what that number means: with only 30 test flowers, one flower is 3.3 percentage points, and several models perform almost identically, so I would not claim the SVM is truly better than the others. I also explained the model using permutation importance, which confirms that petal width and length drive the predictions.
>
> Finally I built a Streamlit app where you enter measurements and get a predicted species with probabilities, plus a warning if the input is outside the range the model was trained on. The code, notebook, tests and documentation are on my GitHub."

## 9. Things you should be able to do live
- Run `python -m src.train` and `streamlit run app.py`.
- Point to the line in `modeling.py` where the test set is split off, and explain why it happens first.
- Explain why the scaler is inside the pipeline.
- Explain why Logistic Regression's higher test score did not change the choice.
