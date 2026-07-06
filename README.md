# Project 2: Data Classification Using AI

**DecodeLabs Industrial Training Kit — Intern Project**

## Goal
Build a basic classification model using a small dataset, applying the fundamentals of supervised learning: load data, split it fairly, train a model, and evaluate it honestly.

## Dataset
**Iris dataset** (via `sklearn.datasets.load_iris`)
- 150 samples, perfectly balanced across 3 species (50 each): *setosa*, *versicolor*, *virginica*
- 4 features per sample: sepal length, sepal width, petal length, petal width (all in cm)

## Pipeline
1. **Load and explore the dataset** — inspect shape, sample rows, and class distribution
2. **Split into training/testing sets** — 80% train / 20% test, shuffled and stratified to keep class balance
3. **Feature scaling** — `StandardScaler` transforms all features to mean = 0, variance = 1, so no single feature dominates distance calculations
4. **Choose optimal K** — tested K = 1 to 20 using 5-fold cross-validation on the training set only (never touching the test set), selecting the K with the lowest average error (Elbow Method)
5. **Train the model** — K-Nearest Neighbors (KNN) classifier with the selected K
6. **Evaluate** — accuracy, F1 score, full classification report, and confusion matrix on the held-out test set
7. **Predict on new data** — classify a brand-new, unseen flower measurement

## Algorithm: K-Nearest Neighbors (KNN)
KNN classifies a new data point by looking at its `K` closest neighbors in the training data and taking a majority vote of their labels. It's one of the simplest supervised learning algorithms, with no complex internal parameters to learn — just distance comparisons.

## Results
- **Optimal K selected:** 5 (via cross-validation, not guessed)
- **Accuracy:** 93.33%
- **F1 Score (weighted):** 0.9327
- Only 2 misclassifications out of 30 test samples (both *virginica* mistaken for *versicolor*)

*Note: accuracy is not 100% because the model is properly scaled and validated with cross-validation — a perfect score on this dataset is usually a sign of overfitting or a flawed evaluation process, not genuine model quality.*

## How to Run
1. Install dependencies:
pip install pandas scikit-learn
2. Run the script:
python classifier.py
3. Output will print step-by-step in the terminal: dataset overview → train/test split → feature scaling confirmation → K-tuning results → model training → evaluation metrics → final prediction.

## Key Skills Demonstrated
- Data handling and exploration with pandas
- Supervised learning fundamentals (train/test split, avoiding data leakage)
- Feature scaling and why it matters for distance-based algorithms
- Model selection via cross-validation (avoiding overfitting when choosing hyperparameters)
- Model evaluation beyond raw accuracy (F1 score, confusion matrix, precision/recall trade-offs)