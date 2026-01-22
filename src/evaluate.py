import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Évalue un modèle de classification
    """

    y_pred = model.predict(X_test)

    print(f"\n📊 Résultats pour {model_name}")
    print("-" * 40)
    print("Accuracy :", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    # Matrice de confusion
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Low", "Moderate", "High"],
        yticklabels=["Low", "Moderate", "High"]
    )

    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.show()
