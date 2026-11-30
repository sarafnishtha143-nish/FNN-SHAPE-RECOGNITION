
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Input


def build_model():

    model = Sequential([

        # Input Layer
        Input(shape=(16384,)),

        # Hidden Layer 1
        Dense(128, activation="relu"),

        # Hidden Layer 2
        Dense(64, activation="relu"),

        # Output Layer
        Dense(3, activation="softmax")

    ])

    # Compile Model
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":

    model = build_model()

    print("\nFNN MODEL ARCHITECTURE")
    print("======================")

    model.summary()

    print("\nMODEL COMPILATION")
    print("=================")

    print("Optimizer: Adam")
    print("Loss Function: Sparse Categorical Crossentropy")
    print("Metrics: Accuracy")

    print("\nFNN MODEL READY FOR TRAINING!")
