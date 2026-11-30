
import cv2
import numpy as np
import tensorflow as tf


# Step 1: Load Trained Model
model = tf.keras.models.load_model(
    "models/shape_recognition_model.keras"
)

# Step 2: Class Names
class_names = ["Heart", "Star", "Rhombus"]


# Step 3: Open Webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Webcam not found!")
    exit()

print("Webcam Started!")
print("Press Q to Exit")


# Step 4: Live Webcam Loop
while True:

    ret, frame = camera.read()

    if not ret:
        print("Error: Cannot read camera frame!")
        break

    # Step 5: Convert Frame to Grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Step 6: Resize Frame
    resized = cv2.resize(gray, (128, 128))

    # Step 7: Normalize Image
    normalized = resized.astype("float32") / 255.0

    # Step 8: Flatten Image
    flattened = normalized.reshape(1, 16384)

    # Step 9: Predict Shape
    prediction = model.predict(flattened, verbose=0)

    predicted_class = np.argmax(prediction)

    confidence = np.max(prediction) * 100

    shape_name = class_names[predicted_class]

    # Step 10: Display Prediction
    text = f"{shape_name}: {confidence:.2f}%"

    cv2.putText(
        frame,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("FNN Live Shape Recognition", frame)

    # Step 11: Press Q to Exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# Step 12: Release Webcam
camera.release()
cv2.destroyAllWindows()

print("Webcam Closed Successfully!")
