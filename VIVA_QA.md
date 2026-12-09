# Viva / Interview Questions with Answers: Iris Classification

Answers are written in simple language you can say out loud. Numbers refer to the actual run in this repository.

---

### A. Project understanding

**1. What problem does this project solve?**
It predicts which of three iris species (setosa, versicolor, virginica) a flower belongs to, using four measurements: sepal length, sepal width, petal length and petal width. It is a multi-class classification problem.

**2. What is the difference between classification and regression?**
Classification predicts a category (which species). Regression predicts a number (for example a house price). Here the output is a category, so it is classification.

**3. What is supervised learning?**
The model learns from examples where the right answer is already known. Here each training flower comes with its true species.

**4. Describe the dataset.**
Fisher's classic Iris data: 150 flowers, 50 per species, four numeric features and no missing values. It contains one exact duplicate row, which I kept because it is a genuine repeated measurement.

### B. Methodology

**5. Why did you split the data into training and test sets?**
To measure performance on flowers the model has never seen. If you test on the data you trained on, the score only shows how well the model memorised, not how well it generalises.

**6. What does "stratified" mean and why use it?**
Each species keeps the same proportion in the training and test sets. With a test set of only 30 flowers, a random split could easily leave one species under-represented. Stratified gives exactly 10 of each.

**7. What is `random_state` for?**
It fixes the random number generator so the split and the random models give the same results every time. This makes the work reproducible.

**8. What is cross-validation and why did you use it?**
Split the training data into 5 parts. Train on 4 parts, validate on the 5th, rotate so every part is used for validation once, then average. It gives a more stable estimate than a single split, which matters with just 120 training flowers. I used it for tuning and for choosing the model, so the test set stayed untouched.

**9. What is data leakage and how did you avoid it?**
Leakage is when information from the test data influences training. A common source is scaling the whole dataset before splitting. I put the `StandardScaler` inside a scikit-learn `Pipeline`, so within cross-validation the scaler learns from the training folds only. I also split off the test set before doing any modelling.

**10. Why do some models need feature scaling and others not?**
Logistic regression, KNN and SVM depend on distances or the size of feature values, so a feature measured in larger numbers can dominate. Scaling puts features on the same footing. Decision trees, random forests and Naive Bayes do not depend on feature scale in the same way.

**11. What is a hyper-parameter? How did you tune them?**
A setting chosen before training, such as `C` for SVM or `n_neighbors` for KNN. I used `GridSearchCV`, which tries every combination in a small grid and picks the best by cross-validated accuracy.

### C. Algorithms

**12. How does K-Nearest Neighbors work?**
To classify a new flower, it finds the *k* most similar training flowers (by distance) and takes a majority vote of their species.

**13. How does an SVM work, and what do C and gamma do?**
It looks for the boundary that separates classes with the widest possible margin. The RBF kernel lets that boundary be curved. `C` controls how strictly it avoids misclassifying training points (large C = strict, risk of overfitting). `gamma` controls how far the influence of a single training point reaches (large gamma = very local, wiggly boundary). My best values were C=1, gamma=0.1.

**14. How does a Random Forest differ from a Decision Tree?**
A decision tree is one flowchart of questions and can overfit. A random forest trains many trees, each on a random sample of flowers and a random subset of features, and lets them vote. Averaging many different trees reduces overfitting.

**15. Why is Naive Bayes called "naive"?**
It assumes the features are independent of each other once the species is known. That is not true here (petal length and width correlate at 0.96) but the model still performs reasonably well (CV accuracy 0.95).

### D. Evaluation

**16. Explain accuracy, precision, recall and F1 with an example from your results.**
On the 30 test flowers, the SVM got 29 right: accuracy 29/30 = 0.967. It predicted 11 flowers as virginica and 10 were truly virginica, so precision for virginica is 10/11 = 0.909. Of the 10 real versicolor flowers it found 9, so recall for versicolor is 0.90. F1 combines precision and recall into one number and is low if either is low.

**17. What does the confusion matrix tell you that accuracy does not?**
It shows *where* the errors are. Mine shows a perfect setosa row and a single mistake: one versicolor predicted as virginica. So the species that overlap are versicolor and virginica.

**18. What is the difference between macro and weighted averaging?**
Macro averages the per-class scores equally. Weighted averages them according to how many samples each class has. They are identical here because the classes are the same size.

**19. Is accuracy a good metric for this dataset?**
Yes, fairly, because the classes are perfectly balanced. On an imbalanced dataset accuracy can be misleading, so I still report per-class precision, recall and F1.

### E. Judgment and critical thinking

**20. Logistic Regression scored 100 % on the test set but you chose the SVM. Why?**
I chose the model by cross-validation on the training data, not by the test score. If I picked whichever model scored best on the test set, I would be fitting my choice to those particular 30 flowers and the final result would be optimistic. Also, one flower is 3.3 percentage points, and the differences between the top models are smaller than the variation across cross-validation folds. So I cannot honestly claim any of them is better, and I decided the rule before seeing the test results.

**21. Is 96.7 % accuracy reliable?**
It is an estimate with real uncertainty because the test set has only 30 flowers; one more or fewer mistakes would change it by 3.3 points. It is best read as "roughly 95-100 %", not as an exact figure. A better estimate would use repeated or nested cross-validation.

**22. What do the permutation-importance results mean?**
Shuffling petal width reduced test accuracy by about 0.30 and petal length by about 0.23, while sepal length made essentially no difference. So the model relies mainly on the petal measurements, which matches what the EDA showed. Because petal length and width are correlated, they can share importance, and with 30 test flowers the values are noisy.

**23. What are the limitations of this project?**
Small dataset and test set; only three classes, so the model cannot say "none of these"; a clean teaching dataset that is easier than real data; tuning and ranking used the same cross-validation, so CV scores are slightly optimistic.

**24. How would you improve it?**
Use nested or repeated cross-validation with confidence intervals, check probability calibration, flag out-of-distribution inputs, test on genuinely new measurements, and deploy the app online.

### F. Engineering

**25. Why does the app retrain if the saved model is missing or from a different scikit-learn version?**
Saved (pickled) models can break or behave differently across library versions. Retraining takes seconds, so the app checks the version and rebuilds when needed instead of risking a silent error.

**26. Why does the app read its metrics from a file instead of typing the numbers in?**
So the numbers always match the code that produced them. Hard-coded results can become wrong or even be fabricated; here every metric comes from the actual run.

**27. Why is `SVC(probability=True)` not used?**
scikit-learn 1.9 deprecates it (it prints a FutureWarning and it is scheduled for removal), so I use a calibration wrapper, `CalibratedClassifierCV`, to give the SVM probabilities. That works on both the newest and the oldest scikit-learn versions I tested, so the project will not break when the old option is removed.
