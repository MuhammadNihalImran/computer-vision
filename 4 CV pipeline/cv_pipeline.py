# 1 Image Acquisition & Input
import cv2
import numpy as np
import os
import random
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# --- Configuration ---
SHOW_WINDOWS = False # Set to True to display OpenCV GUI windows (will block execution until key press)
SAVE_IMAGES = True   # Set to True to save visualization images to disk
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOG_IMAGE_PATH = os.path.join(BASE_DIR, "Dog.jpg")

print(f"Working Directory: {BASE_DIR}")

# 2 Image Preprocessing
def preprocess_image(img):
    """
    Taman basic preprocessing steps ko perform karta hai:
    - Grayscale conversion
    - Resizing to 224x224
    - Gaussian Blur (Noise reduction)
    - Histogram Equalization (Contrast enhancement)
    - Binary Thresholding
    - Normalization
    """
    # 1. Grayscale space conversion (Chapter 1, Topic 2)
    if len(img.shape) == 3:
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray_img = img.copy()
        
    # 2. Image Resizing (Chapter 1, Topic 3)
    resized_img = cv2.resize(gray_img, (224, 224))
    
    # 3. Noise detection and removal using Gaussian Blur (Chapter 3, Topic 2)
    blurred_img = cv2.GaussianBlur(resized_img, (5, 5), 0)
    
    # 4. Contrast enhancement using Histogram Equalization (Chapter 3, Topic 4)
    # Note: cv2.equalizeHist expects an 8-bit single-channel image
    equalized_img = cv2.equalizeHist(blurred_img)
    
    # 5. Thresholding to extract binary profiles (Chapter 1, Topic 8)
    _, thresh_img = cv2.threshold(equalized_img, 127, 255, cv2.THRESH_BINARY)
    
    # 6. Normalization: Normalize pixel values to [0, 1] (Chapter 1, Topic 7)
    normalized_img = thresh_img / 255.0
    
    return resized_img, equalized_img, thresh_img, normalized_img

# Helper function to generate training/testing dataset
def generate_dataset(base_image_path, num_samples_per_class=30):
    """
    Ek synthetic dataset generate karta hai:
    - Class 0: Dog image ke translations aur rotations (Chapter 2, Topic 1)
    - Class 1: Blank canvas pe random shapes (rectangles, circles, lines) (Chapter 1, Topic 3)
    """
    base_img = cv2.imread(base_image_path, cv2.IMREAD_GRAYSCALE)
    if base_img is None:
        print(f"Warning: Base image '{base_image_path}' not found. Generating synthetic base image.")
        # Fallback if Dog.jpg is not available
        base_img = np.zeros((224, 224), dtype=np.uint8)
        cv2.putText(base_img, "DOG", (50, 130), cv2.FONT_HERSHEY_SIMPLEX, 2, 200, 3)
    else:
        base_img = cv2.resize(base_img, (224, 224))
        
    X_imgs = []
    y = []
    
    # Class 0: Transformed dog images
    for i in range(num_samples_per_class):
        angle = random.randint(-30, 30)
        tx = random.randint(-15, 15)
        ty = random.randint(-15, 15)
        
        # Rotation (Chapter 2, Topic 1)
        M_rot = cv2.getRotationMatrix2D((112, 112), angle, 1.0)
        rotated = cv2.warpAffine(base_img, M_rot, (224, 224))
        
        # Translation (Chapter 2, Topic 1)
        M_trans = np.float32([[1, 0, tx], [0, 1, ty]])
        transformed = cv2.warpAffine(rotated, M_trans, (224, 224))
        
        # Add random blur variation
        if random.random() > 0.5:
            transformed = cv2.GaussianBlur(transformed, (5, 5), 0)
            
        X_imgs.append(transformed)
        y.append(0)
        
    # Class 1: Synthetic Shapes (Rectangles, Circles, Lines)
    for i in range(num_samples_per_class):
        canvas = np.zeros((224, 224), dtype=np.uint8)
        num_shapes = random.randint(3, 7)
        for _ in range(num_shapes):
            shape_type = random.choice(['rect', 'circle', 'line'])
            color = random.randint(100, 255)
            thickness = random.randint(1, 5)
            
            if shape_type == 'rect':
                pt1 = (random.randint(10, 100), random.randint(10, 100))
                pt2 = (random.randint(120, 210), random.randint(120, 210))
                cv2.rectangle(canvas, pt1, pt2, color, thickness)
            elif shape_type == 'circle':
                center = (random.randint(50, 170), random.randint(50, 170))
                radius = random.randint(15, 45)
                cv2.circle(canvas, center, radius, color, thickness)
            elif shape_type == 'line':
                pt1 = (random.randint(10, 210), random.randint(10, 210))
                pt2 = (random.randint(10, 210), random.randint(10, 210))
                cv2.line(canvas, pt1, pt2, color, thickness)
                
        if random.random() > 0.5:
            canvas = cv2.GaussianBlur(canvas, (5, 5), 0)
            
        X_imgs.append(canvas)
        y.append(1)
        
    return X_imgs, np.array(y)

# 3 Feature Extraction & 4 Feature Representation
def build_sift_vocabulary(train_images, num_clusters=20):
    """
    Sift features extract kar ke KMeans visual vocabulary (BOVW) banata hai.
    """
    sift = cv2.SIFT_create()
    all_descriptors = []
    
    print("Extracting SIFT descriptors for visual vocabulary...")
    for img in train_images:
        _, equalized_img, _, _ = preprocess_image(img)
        _, descriptors = sift.detectAndCompute(equalized_img, None)
        if descriptors is not None:
            all_descriptors.append(descriptors)
            
    if len(all_descriptors) > 0:
        all_descriptors = np.vstack(all_descriptors)
    else:
        # Fallback agar koi SIFT features na milein
        all_descriptors = np.zeros((1, 128), dtype=np.float32)
        
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init='auto')
    kmeans.fit(all_descriptors)
    return kmeans

def compute_bovw_histogram(descriptors, kmeans, num_clusters=20):
    """
    Visual words ke occurrences ka histogram compute karta hai.
    """
    histogram = np.zeros(num_clusters, dtype=np.float32)
    if descriptors is not None and len(descriptors) > 0:
        words = kmeans.predict(descriptors)
        for w in words:
            histogram[w] += 1
        # L1 Normalization
        sum_val = np.sum(histogram)
        if sum_val > 0:
            histogram /= sum_val
    return histogram

def extract_features(img, sift, hog, kmeans, num_clusters=20):
    """
    SIFT BOVW histogram aur HOG shape descriptors ko extract aur concatenate karta hai.
    """
    _, equalized_img, _, _ = preprocess_image(img)
    
    # SIFT local descriptors
    _, sift_descriptors = sift.detectAndCompute(equalized_img, None)
    bovw_hist = compute_bovw_histogram(sift_descriptors, kmeans, num_clusters)
    
    # HOG shape descriptors: resizing to 64x64 for standard window computation
    img_64 = cv2.resize(equalized_img, (64, 64))
    hog_descriptors = hog.compute(img_64).flatten()
    
    # Concatenate features
    feature_vector = np.concatenate((bovw_hist, hog_descriptors))
    return feature_vector

def run_single_image_demo():
    """
    Ek single image (Dog.jpg) pe pipeline ke basic operations show aur save karta hai.
    """
    print("\n--- Running Single Image Demo ---")
    img = cv2.imread(DOG_IMAGE_PATH)
    if img is None:
        print(f"Error: Could not load base image from {DOG_IMAGE_PATH}")
        return
        
    # Preprocessing
    resized_img, equalized_img, thresh_img, normalized_img = preprocess_image(img)
    
    # Canny Edge Detection (Chapter 3, Topic 2)
    edges = cv2.Canny(equalized_img, 100, 200)
    
    # FAST Corner Detection (Chapter 3, Topic 3)
    fast = cv2.FastFeatureDetector_create()
    keypoints = fast.detect(equalized_img, None)
    drawn_fast_keypoints = cv2.drawKeypoints(img, keypoints, None, color=(0, 255, 0))
    
    # SIFT Feature Descriptors (Chapter 3, Topic 4)
    sift = cv2.SIFT_create()
    sift_kps, _ = sift.detectAndCompute(equalized_img, None)
    drawn_sift_keypoints = cv2.drawKeypoints(img, sift_kps, None, color=(255, 0, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    
    # Output display / saving
    if SAVE_IMAGES:
        cv2.imwrite(os.path.join(BASE_DIR, "1_resized_grayscale.jpg"), resized_img)
        cv2.imwrite(os.path.join(BASE_DIR, "2_equalized_contrast.jpg"), equalized_img)
        cv2.imwrite(os.path.join(BASE_DIR, "3_binary_threshold.jpg"), thresh_img)
        cv2.imwrite(os.path.join(BASE_DIR, "4_canny_edges.jpg"), edges)
        cv2.imwrite(os.path.join(BASE_DIR, "5_fast_keypoints.jpg"), drawn_fast_keypoints)
        cv2.imwrite(os.path.join(BASE_DIR, "6_sift_keypoints.jpg"), drawn_sift_keypoints)
        print("Demo visualization images saved to the folder successfully!")
        
    if SHOW_WINDOWS:
        cv2.imshow("Original Dog Image", img)
        cv2.imshow("Equalized Image", equalized_img)
        cv2.imshow("Binary Thresholded", thresh_img)
        cv2.imshow("Canny Edges", edges)
        cv2.imshow("FAST Keypoints (Green)", drawn_fast_keypoints)
        cv2.imshow("SIFT Keypoints (Red)", drawn_sift_keypoints)
        print("Press any key on OpenCV windows to proceed...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def main():
    # 1. Single Image Demo run karein
    run_single_image_demo()
    
    # 2. Dataset Generation (Class 0: Dogs, Class 1: Synthetic Shapes)
    print("\n--- Generating Dataset ---")
    X_raw, y = generate_dataset(DOG_IMAGE_PATH, num_samples_per_class=40)
    
    # Split into train & test sets (75% Train, 25% Test)
    indices = list(range(len(X_raw)))
    random.seed(42)
    random.shuffle(indices)
    
    split_idx = int(0.75 * len(X_raw))
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]
    
    X_train_raw = [X_raw[i] for i in train_idx]
    y_train = y[train_idx]
    X_test_raw = [X_raw[i] for i in test_idx]
    y_test = y[test_idx]
    
    print(f"Dataset Split: {len(X_train_raw)} Train, {len(X_test_raw)} Test samples.")
    
    # 3. Visual Vocabulary (BOVW) fit karein training images pe
    kmeans = build_sift_vocabulary(X_train_raw, num_clusters=20)
    
    # Initialize detectors
    sift = cv2.SIFT_create()
    # HOG params matching our 64x64 window sizing
    hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
    
    # 4. Feature Extraction & Representation
    print("Extracting SIFT BOVW + HOG combined features...")
    X_train = np.array([extract_features(img, sift, hog, kmeans) for img in X_train_raw])
    X_test = np.array([extract_features(img, sift, hog, kmeans) for img in X_test_raw])
    
    # Feature Normalization (StandardScaler)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 5. Model Training (K-Nearest Neighbors Classifier)
    print("Training KNeighborsClassifier...")
    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train_scaled, y_train)
    
    # 6. Evaluation and Testing
    print("\n--- Model Evaluation Results ---")
    y_pred = model.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Class 0: Dogs", "Class 1: Shapes"]))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

if __name__ == "__main__":
    main()
