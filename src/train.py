
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, classification_report

from model import build_model
from main import load_dataset, split_dataset


def train_model():

    print("\n================================")
    print("FNN MODEL TRAINING STARTED")
    print("================================")

    # Step 1: Load Dataset
    X, y = load_dataset()

    # Step 2: Split Dataset
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    print("\nTraining Data:", X_train.shape)
    print("Testing Data:", X_test.shape)

    # Step 3: Build Model
    model = build_model()

    # Step 4: Train Model
    history = model.fit(
        X_train,
        y_train,
        epochs=20,
        batch_size=32,
        validation_data=(X_test, y_test),
        verbose=1
    )

    # Step 5: Evaluate Model
    loss, accuracy = model.evaluate(X_test, y_test)

    print("\nTest Loss:", loss)
    print("Test Accuracy:", accuracy * 100, "%")

    os.makedirs("models", exist_ok=True)

    # Step 6: Save Model
    model.save("models/shape_recognition_model.keras")

    # Step 7: Predictions
    y_probabilities = model.predict(X_test)

    y_pred = y_probabilities.argmax(axis=1)

    # Step 8: Classification Report
    class_names = ["Heart", "Star", "Rhombus"]

    print("\n================================")
    print("CLASSIFICATION REPORT")
    print("================================")

    report = classification_report(
        y_test,
        y_pred,
        target_names=class_names
    )

    print(report)

    # Step 9: Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    print("\nCONFUSION MATRIX")
    print(cm)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title("FNN Shape Recognition - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.savefig("models/confusion_matrix.png")
    plt.show()
    plt.close()

    print("\nConfusion Matrix saved successfully!")
    print("\nFNN MODEL EVALUATION COMPLETED!")


if __name__ == "__main__":
    train_model()
