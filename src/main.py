
import cv2
import numpy as np
import random
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


# ==========================================
# STEP 1: RANDOM SETTINGS
# ==========================================

random.seed(42)
np.random.seed(42)


# ==========================================
# STEP 2: PROJECT SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"

IMAGE_SIZE = 128
DISPLAY_SIZE = 384
IMAGES_PER_CLASS = 1000

CLASSES = ["heart", "star", "rhombus"]

LABEL_MAPPING = {
    "heart": 0,
    "star": 1,
    "rhombus": 2
}


# ==========================================
# STEP 3: CREATE WHITE CANVAS
# ==========================================

def create_canvas():

    canvas = np.ones(
        (IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.uint8
    ) * 255

    return canvas


# ==========================================
# STEP 4: CREATE HEART
# ==========================================

def create_heart():

    canvas = create_canvas()

    t = np.linspace(0, 2 * np.pi, 150)

    x = 16 * np.sin(t) ** 3

    y = (
        13 * np.cos(t)
        - 5 * np.cos(2 * t)
        - 2 * np.cos(3 * t)
        - np.cos(4 * t)
    )

    x = x * 2.5 + IMAGE_SIZE / 2
    y = -y * 2.5 + IMAGE_SIZE / 2

    points = np.column_stack((x, y)).astype(np.int32)

    cv2.fillPoly(canvas, [points], color=0)

    return canvas


# ==========================================
# STEP 5: CREATE STAR
# ==========================================

def create_star():

    canvas = create_canvas()

    points = []

    center_x = IMAGE_SIZE // 2
    center_y = IMAGE_SIZE // 2

    outer_radius = 48
    inner_radius = 22

    for i in range(10):

        angle = -np.pi / 2 + i * np.pi / 5

        if i % 2 == 0:
            radius = outer_radius
        else:
            radius = inner_radius

        x = center_x + radius * np.cos(angle)
        y = center_y + radius * np.sin(angle)

        points.append([int(x), int(y)])

    points = np.array(points, dtype=np.int32)

    cv2.fillPoly(canvas, [points], color=0)

    return canvas


# ==========================================
# STEP 6: CREATE RHOMBUS
# ==========================================

def create_rhombus():

    canvas = create_canvas()

    center_x = IMAGE_SIZE // 2
    center_y = IMAGE_SIZE // 2

    points = np.array([
        [center_x, center_y - 48],
        [center_x + 35, center_y],
        [center_x, center_y + 48],
        [center_x - 35, center_y]
    ], dtype=np.int32)

    cv2.fillPoly(canvas, [points], color=0)

    return canvas


# ==========================================
# STEP 7: DISPLAY THREE SEPARATE SHAPES
# ==========================================

def show_individual_shapes():

    shapes = {
        "HEART": create_heart(),
        "STAR": create_star(),
        "RHOMBUS": create_rhombus()
    }

    positions = [
        (0, 50),
        (420, 50),
        (840, 50)
    ]

    for (shape_name, image), position in zip(
        shapes.items(), positions
    ):

        display_image = cv2.resize(
            image,
            (DISPLAY_SIZE, DISPLAY_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        cv2.namedWindow(shape_name, cv2.WINDOW_NORMAL)

        cv2.resizeWindow(shape_name, 400, 430)

        cv2.moveWindow(
            shape_name,
            position[0],
            position[1]
        )

        cv2.imshow(shape_name, display_image)

    print("\nThree shapes displayed separately.")

    print("Press any key to continue...")

    cv2.waitKey(0)

    cv2.destroyAllWindows()


# ==========================================
# STEP 8: CREATE IMAGE VARIATIONS
# ==========================================

def create_variation(image):

    angle = random.uniform(-30, 30)

    scale = random.uniform(0.75, 1.10)

    shift_x = random.randint(-10, 10)
    shift_y = random.randint(-10, 10)

    center = (IMAGE_SIZE // 2, IMAGE_SIZE // 2)

    matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        scale
    )

    matrix[0, 2] += shift_x
    matrix[1, 2] += shift_y

    transformed_image = cv2.warpAffine(
        image,
        matrix,
        (IMAGE_SIZE, IMAGE_SIZE),
        borderValue=255
    )

    return transformed_image


# ==========================================
# STEP 9: GENERATE AND SAVE DATASET
# ==========================================

def generate_dataset():

    shapes = {
        "heart": create_heart,
        "star": create_star,
        "rhombus": create_rhombus
    }

    for shape_name, shape_function in shapes.items():

        shape_folder = DATASET_DIR / shape_name

        shape_folder.mkdir(parents=True, exist_ok=True)

        print(f"\nGenerating {shape_name} images...")

        original_image = shape_function()

        for i in range(IMAGES_PER_CLASS):

            image = create_variation(original_image)

            filename = f"{shape_name}_{i + 1:04d}.png"

            image_path = shape_folder / filename

            cv2.imwrite(str(image_path), image)

        print(f"{shape_name} dataset completed!")

    print("\nAll 3000 images generated successfully!")


# ==========================================
# STEP 10: CHECK EXISTING DATASET
# ==========================================

def check_dataset():

    for class_name in CLASSES:

        class_folder = DATASET_DIR / class_name

        image_files = list(class_folder.glob("*.png"))

        if len(image_files) != IMAGES_PER_CLASS:

            return False

    return True


# ==========================================
# STEP 11: DISPLAY DATASET SAMPLES
# ==========================================

def show_dataset_samples():

    plt.figure(figsize=(12, 7))

    for row, class_name in enumerate(CLASSES):

        class_folder = DATASET_DIR / class_name

        image_files = list(class_folder.glob("*.png"))

        selected_images = random.sample(
            image_files,
            min(5, len(image_files))
        )

        for col, image_path in enumerate(selected_images):

            image = cv2.imread(str(image_path))

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            plt.subplot(3, 5, row * 5 + col + 1)

            plt.imshow(image)

            plt.title(class_name.capitalize())

            plt.axis("off")

    plt.tight_layout()

    plt.show()


# ==========================================
# STEP 12: LOAD AND PREPROCESS DATASET
# ==========================================

def load_dataset():

    images = []
    labels = []

    for class_name, label in LABEL_MAPPING.items():

        class_folder = DATASET_DIR / class_name

        image_files = sorted(class_folder.glob("*.png"))

        for image_path in image_files:

            image = cv2.imread(
                str(image_path),
                cv2.IMREAD_GRAYSCALE
            )

            if image is None:
                continue

            image = cv2.resize(
                image,
                (IMAGE_SIZE, IMAGE_SIZE)
            )

            images.append(image)

            labels.append(label)

    X = np.array(images, dtype=np.float32)

    y = np.array(labels, dtype=np.int32)

    # Normalize pixel values between 0 and 1
    X = X / 255.0

    # Flatten 128x128 images into 16384 features
    X = X.reshape(X.shape[0], -1)

    print("\nDATASET PREPROCESSING COMPLETED!")

    print("Images shape:", X.shape)

    print("Labels shape:", y.shape)

    return X, y


# ==========================================
# STEP 13: TRAIN TEST SPLIT
# ==========================================

def split_dataset(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTRAIN TEST SPLIT COMPLETED!")

    print("Training images:", X_train.shape)

    print("Testing images:", X_test.shape)

    print("Training labels:", y_train.shape)

    print("Testing labels:", y_test.shape)

    return X_train, X_test, y_train, y_test


# ==========================================
# STEP 14: MAIN EXECUTION
# ==========================================

def main():

    print("=" * 45)

    print("SMART SHAPE RECOGNITION PROJECT")

    print("=" * 45)

    # Display three individual shapes
    show_individual_shapes()

    # Generate dataset only if incomplete
    if check_dataset():

        print("\nExisting 3000 images found!")

        print("Dataset generation skipped.")

    else:

        print("\nDataset is incomplete.")

        generate_dataset()

    # Display random dataset samples
    show_dataset_samples()

    # Load and preprocess dataset
    X, y = load_dataset()

    # Split into training and testing data
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    print("\nPROJECT DATA PREPARATION COMPLETED!")

    print("=" * 45)


if __name__ == "__main__":

    main()
