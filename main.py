from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Iris.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])
    df = df.rename(
        columns={
            "SepalLengthCm": "sepal_length",
            "SepalWidthCm": "sepal_width",
            "PetalLengthCm": "petal_length",
            "PetalWidthCm": "petal_width",
            "Species": "species",
        }
    )
    df["species"] = (
        df["species"].astype(str).str.replace("Iris-", "", regex=False).str.lower()
    )
    print("Dataset shape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nSpecies distribution:")
    print(df["species"].value_counts())
    return df


def explore_data(df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

    for ax, feature in zip(axes.flat, features):
        sns.histplot(data=df, x=feature, hue="species", kde=True, ax=ax, element="step")
        ax.set_title(f"Distribution of {feature.replace('_', ' ').title()}")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_distributions.png", dpi=150)
    plt.close()

    pairplot = sns.pairplot(df, hue="species", corner=True, diag_kind="hist")
    pairplot.fig.suptitle("Iris Feature Pairplot by Species", y=1.02)
    pairplot.savefig(OUTPUT_DIR / "pairplot.png", dpi=150)
    plt.close("all")

    plt.figure(figsize=(8, 6))
    sns.heatmap(df[features].corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()


def train_and_evaluate(df: pd.DataFrame) -> None:
    features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    X = df[features]
    y = LabelEncoder().fit_transform(df["species"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Support Vector Machine": SVC(kernel="rbf", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    species_names = sorted(df["species"].unique())
    results = []

    for name, model in models.items():
        if name in ("Support Vector Machine", "Logistic Regression", "K-Nearest Neighbors"):
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        results.append((name, accuracy))
        print(f"\n{'=' * 50}")
        print(f"Model: {name}")
        print(f"Test Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=species_names))

        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=species_names,
            yticklabels=species_names,
        )
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title(f"Confusion Matrix - {name}")
        plt.tight_layout()
        safe_name = name.lower().replace(" ", "_")
        plt.savefig(OUTPUT_DIR / f"confusion_matrix_{safe_name}.png", dpi=150)
        plt.close()

    best_model, best_acc = max(results, key=lambda item: item[1])
    print(f"\nBest model: {best_model} with {best_acc * 100:.2f}% accuracy")

    summary = pd.DataFrame(results, columns=["Model", "Test Accuracy"])
    summary["Test Accuracy (%)"] = (summary["Test Accuracy"] * 100).round(2)
    summary.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print("\nModel comparison saved to outputs/model_comparison.csv")


def main() -> None:
    print("CodeAlpha Task 1: Iris Flower Classification\n")
    df = load_data()
    explore_data(df)
    train_and_evaluate(df)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
