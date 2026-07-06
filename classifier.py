"""
DecodeLabs - Project 2: Data Classification Using AI
Goal: Build a basic classification model using a small dataset.

Pipeline:
1. Load and understand a dataset
2. Split data into training and testing sets
3. Apply a simple classification algorithm
4. Evaluate the model
"""

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def load_and_explore_data():
    """Step 1: Load the dataset and print a quick summary of it."""
    iris = load_iris()

    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df["species"] = iris.target
    df["species_name"] = df["species"].map(dict(enumerate(iris.target_names)))

    print("=" * 60)
    print("STEP 1: DATASET OVERVIEW")
    print("=" * 60)
    print(f"\nShape: {df.shape[0]} rows, {df.shape[1]} columns")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nClass distribution:")
    print(df["species_name"].value_counts())

    return iris


def split_data(iris):
    """Step 2: Split features/labels into training and testing sets."""
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\n" + "=" * 60)
    print("STEP 2: TRAIN / TEST SPLIT")
    print("=" * 60)
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Testing samples:  {X_test.shape[0]}")

    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    """
    Step 3: Feature Scaling ("The Gatekeeper Rule").

    KNN classifies points based on distance. If one feature has a much
    bigger numeric range than another, it will unfairly dominate that
    distance calculation. StandardScaler fixes this by transforming
    every feature so it has mean = 0 and variance = 1.

    IMPORTANT: we fit the scaler ONLY on the training data, then use
    that same fitted scaler to transform the test data. This avoids
    "data leakage" — the test set must stay unseen during fitting.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\n" + "=" * 60)
    print("STEP 3: FEATURE SCALING (StandardScaler)")
    print("=" * 60)
    print(f"Training data mean (should be ~0): {X_train_scaled.mean():.4f}")
    print(f"Training data variance (should be ~1): {X_train_scaled.var():.4f}")

    return X_train_scaled, X_test_scaled


def find_optimal_k(X_train_scaled, y_train, k_range=range(1, 21)):
    """
    Step 4: Tune K using the Elbow Method — via Cross-Validation.

    IMPORTANT: we only use the TRAINING data here, never the test set.
    Choosing K based on test-set performance would be a form of data
    leakage (indirectly fitting to data meant to be unseen).

    Instead, we use 5-fold cross-validation: split the training set
    into 5 chunks, train on 4 and validate on the 5th, rotate through
    all 5 combinations, and average the error. This gives a much more
    stable measure of each K's true error rate than a single split.

    Very small K (e.g. K=1) tends to overfit / be noisy — it will often
    look artificially good on a small single test split, but cross-
    validation exposes that instability. Very large K tends to
    underfit / oversimplify. The "elbow" is where error rate stops
    dropping sharply and levels off.
    """
    from sklearn.model_selection import cross_val_score

    mean_errors = []

    for k in k_range:
        knn = KNeighborsClassifier(n_neighbors=k)
        scores = cross_val_score(knn, X_train_scaled, y_train, cv=5, scoring="accuracy")
        mean_errors.append(1 - scores.mean())

    optimal_k = k_range[mean_errors.index(min(mean_errors))]

    print("\n" + "=" * 60)
    print("STEP 4: TUNING K (Elbow Method via 5-fold Cross-Validation)")
    print("=" * 60)
    for k, err in zip(k_range, mean_errors):
        marker = "  <-- lowest error" if k == optimal_k else ""
        print(f"K={k:2d}  Mean CV error={err:.4f}{marker}")
    print(f"\nOptimal K selected: {optimal_k}")

    return optimal_k


def train_model(X_train_scaled, y_train, n_neighbors=5):
    """Step 5: Train a KNN classifier on the SCALED features using the chosen K."""
    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X_train_scaled, y_train)

    print("\n" + "=" * 60)
    print("STEP 5: MODEL TRAINING COMPLETE")
    print("=" * 60)
    print(f"Model: K-Nearest Neighbors (k={n_neighbors})")

    return model


def evaluate_model(model, X_test_scaled, y_test, target_names):
    """Step 6: Evaluate the trained model on the test set."""
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    print("\n" + "=" * 60)
    print("STEP 6: MODEL EVALUATION")
    print("=" * 60)
    print(f"\nAccuracy: {accuracy * 100:.2f}%")
    print(f"F1 Score (weighted): {f1:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    return y_pred


def predict_new_sample(model, scaler, iris, sample):
    """Step 7 (bonus): Predict the class of a brand-new, unseen sample."""
    # The new sample must go through the SAME scaling as the training data
    sample_scaled = scaler.transform([sample])
    predicted_class = model.predict(sample_scaled)[0]
    predicted_name = iris.target_names[predicted_class]

    print("\n" + "=" * 60)
    print("STEP 7: PREDICTING A NEW SAMPLE")
    print("=" * 60)
    print(f"Sample (raw): {sample}")
    print(f"Predicted species: {predicted_name}")


def main():
    iris = load_and_explore_data()
    X_train, X_test, y_train, y_test = split_data(iris)

    scaler = StandardScaler()
    X_train_scaled, X_test_scaled = scale_features(X_train, X_test)
    scaler.fit(X_train)  # keep this fitted scaler for the new-sample prediction later

    optimal_k = find_optimal_k(X_train_scaled, y_train)

    model = train_model(X_train_scaled, y_train, n_neighbors=optimal_k)
    evaluate_model(model, X_test_scaled, y_test, iris.target_names)
    predict_new_sample(model, scaler, iris, [5.1, 3.5, 1.4, 0.2])


if __name__ == "__main__":
    main()