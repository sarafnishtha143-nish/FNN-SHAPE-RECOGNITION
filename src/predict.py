
import cv2
import numpy as np
import tensorflow as tf


# Step 1: Load Trained Model
model = tf.keras.models.load_model(
    "models/shape_recognition_model.keras"
)

# Step 2: Class Names
class_names = ["Heart", "Star", "Rhombus"]


def predict_shape(image_path):

    # Step 3: Read Image
    image = cv2.imread(image_path)

    if image is None:
        print("Error: Image not found!")
        return

    # Step 4: Display Original Image
    cv2.imshow("Input Image", image)

    # Step 5: Convert to Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Step 6: Resize Image
    resized = cv2.resize(gray, (128, 128))

    # Step 7: Normalize Image
    normalized = resized.astype("float32") / 255.0

    # Step 8: Flatten Image
    flattened = normalized.reshape(1, 16384)

    # Step 9: Model Prediction
    prediction = model.predict(flattened, verbose=0)

    predicted_class = np.argmax(prediction)

    confidence = np.max(prediction) * 100

    # Step 10: Display Result
    print("\n==============================")
    print("SHAPE RECOGNITION RESULT")
    print("==============================")

    print("Predicted Shape:", class_names[predicted_class])
    print("Confidence:", round(confidence, 2), "%")

    # Step 11: Display Prediction
    cv2.putText(
        image,
        class_names[predicted_class],
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Shape Prediction", image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":

    image_path = input("Enter Image Path: ")

    predict_shape(image_path)
