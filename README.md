# Image Processing & Computer Vision Handbook

Welcome to the **Image Processing & Computer Vision Handbook**. This repository is a structured, step-by-step learning guide covering the fundamental concepts of image processing and classical computer vision using **Python** and **OpenCV** (with references to **PIL** and **Matplotlib**).

This handbook organizes and translates personal study notes into clean, detailed explanations. It ranges from basic image loading to building an end-to-end computer vision classification pipeline.

---

## Table of Contents

1. [Chapter 1: Image Basics & Acquisition](#chapter-1-image-basics--acquisition)
   - [Reading, Displaying, and Writing Images](#1-reading-displaying-and-writing-images)
   - [Basic Manipulations (Cropping, Flipping, Slicing)](#2-basic-manipulations-cropping-flipping-slicing)
   - [Drawing Shapes & Overlaying Text](#3-drawing-shapes--overlaying-text)
   - [Interactive Mouse Callbacks](#4-interactive-mouse-callbacks)
   - [Color Space Conversions](#5-color-space-conversions)
   - [Image Resizing & Interpolation](#6-image-resizing--interpolation)
   - [Image Normalization](#7-image-normalization)
   - [Image Thresholding](#8-image-thresholding)
2. [Chapter 2: Image Transformations](#chapter-2-image-transformations)
   - [Geometric Transformations (Translation, Rotation, Affine, Perspective)](#1-geometric-transformations)
   - [Filtering & Smoothing (Gaussian, Median, Bilateral)](#2-filtering--smoothing)
   - [Morphological Operations (Erosion, Dilation, Opening, Closing)](#3-morphological-operations)
   - [Intensity Transformations (Histogram Equalization)](#4-intensity-transformations)
3. [Chapter 3: Feature Detection & Description](#chapter-3-feature-detection--description)
   - [Introduction to Features](#1-introduction-to-features)
   - [Edge Detection Operators](#2-edge-detection-operators)
   - [Corner & Keypoint Detection](#3-corner--keypoint-detection)
   - [Feature Descriptors (SIFT, SURF, ORB, BRIEF)](#4-feature-descriptors)
4. [Chapter 4: End-to-End Computer Vision Pipeline](#chapter-4-end-to-end-computer-vision-pipeline)
   - [Pipeline Workflow Walkthrough](#pipeline-workflow-walkthrough)
   - [Code Reference (`cv_pipeline.py`)](#code-reference-cv_pipelinepy)

---

## Chapter 1: Image Basics & Acquisition

### 1. Reading, Displaying, and Writing Images
Before performing any analysis, you must read the image data from storage into memory.
- **OpenCV** reads images in **BGR (Blue, Green, Red)** format by default.
- **PIL (Python Imaging Library)** and **Matplotlib** read and display images in **RGB (Red, Green, Blue)** format.

#### OpenCV Implementation
Refer to [image_read.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/1%20Image%20Basic/1%20Image%20Reading%20%26%20Writing%20%28OpenCV%20%26%20PIL%29/image_read.py) and [image_write.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/1%20Image%20Basic/1%20Image%20Reading%20%26%20Writing%20%28OpenCV%20%26%20PIL%29/image_write.py):
```python
import cv2

# Load an image (returns a NumPy array in BGR format)
img = cv2.imread("Dog.jpg")

# Display in a window named "My Image"
cv2.imshow("My Image", img)

# Keep the window open until a key is pressed (0 means wait indefinitely)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Save/write the image to disk
cv2.imwrite("Dog_copy.jpg", img)
```

#### PIL Implementation
Refer to [image_PLT.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/1%20Image%20Basic/1%20Image%20Reading%20%26%20Writing%20%28OpenCV%20%26%20PIL%29/image_PLT.py):
```python
from PIL import Image

# Load the image in RGB format
img = Image.open("Dog.jpg")

# Open with the default system viewer
img.show()

# Save the image
img.save("newdog.jpg")
```

---

### 2. Basic Manipulations (Cropping, Flipping, Slicing)
Images loaded via OpenCV are representationally standard multi-dimensional NumPy arrays (`height, width, channels`). You can manipulate them using NumPy indexing.

#### Channel Slicing
Because OpenCV uses **BGR** ordering, slicing along the third dimension returns the respective color intensities:
```python
# Slicing channels (Height, Width, ChannelIndex)
blue_channel = img[:, :, 0]   # Index 0 is Blue
green_channel = img[:, :, 1]  # Index 1 is Green
red_channel = img[:, :, 2]    # Index 2 is Red
```

#### Flipping and Cropping
Refer to [main.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/5%20image%20processing%20uing%20opencv/main.py):
```python
# Flip the image vertically (0 = vertical, 1 = horizontal, -1 = both)
img_flip = cv2.flip(img, 0)

# Crop a region of interest (ROI) using array slicing: img[y_start:y_end, x_start:x_end]
img_crop = img[0:400, 0:400]
```

---

### 3. Drawing Shapes & Overlaying Text
You can overlay annotations directly onto images, which is useful for displaying bounding boxes, keypoints, and classification labels.

Refer to [main1.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/5%20image%20processing%20uing%20opencv/main1.py):
```python
import cv2
import numpy as np

# Create a blank black canvas (512x512 pixels, 3 color channels)
img = np.zeros((512, 512, 3), np.uint8)

# Rectangle: cv2.rectangle(image, pt1_top_left, pt2_bottom_right, color_tuple, thickness)
# Setting thickness=-1 fills the shape completely
cv2.rectangle(img, pt1=(100, 100), pt2=(300, 300), color=(255, 0, 0), thickness=-1)

# Circle: cv2.circle(image, center_coordinates, radius, color_tuple, thickness)
cv2.circle(img, center=(300, 300), radius=100, color=(0, 255, 0), thickness=5)

# Line: cv2.line(image, pt1_start, pt2_end, color_tuple, thickness)
cv2.line(img, pt1=(50, 50), pt2=(400, 400), color=(0, 0, 255), thickness=2)

# Text: cv2.putText(image, text, origin_bottom_left, font, scale, color, thickness)
cv2.putText(img, text='OpenCV', org=(10, 200), fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=4, color=(255, 255, 255), thickness=2)
```

---

### 4. Interactive Mouse Callbacks
OpenCV allows you to bind mouse events (clicks, movement, drag-releases) to custom callback functions.

Refer to [main2.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/5%20image%20processing%20uing%20opencv/main2.py):
```python
import cv2

flag = False
ix, iy = 0, 0

def crop(event, x, y, flags, param):
    global flag, ix, iy
    # Left mouse button click down sets starting coordinates
    if event == cv2.EVENT_LBUTTONDOWN:
        flag = True
        ix, iy = x, y
    # Releasing the left mouse button finishes drawing the rectangle and crops the ROI
    elif event == cv2.EVENT_LBUTTONUP:
        flag = False
        cv2.rectangle(img, pt1=(ix, iy), pt2=(x, y), color=(0, 255, 255), thickness=2)
        cropped_img = img[iy:y, ix:x]
        cv2.imshow('Cropped Image', cropped_img)

cv2.namedWindow(winname='Image')
cv2.setMouseCallback('Image', crop)

while True:
    cv2.imshow('Image', img)
    if cv2.waitKey(1) & 0xFF == ord('x'):  # Press 'x' to exit loop
        break
cv2.destroyAllWindows()
```

---

### 5. Color Space Conversions
A **color space** represents colors numerically. Converting between color spaces is a foundational step in preprocessing since different tasks require different color representations.

- **BGR / RGB**: Standard spaces for displaying images.
- **Grayscale**: Reduces 3 channels to 1 (intensity), which saves computational power and is sufficient for edge and feature detection.
- **HSV (Hue, Saturation, Value)**: Separates color information (Hue) from lighting/brightness (Value). Excellent for color tracking and thresholding under variable lighting.
- **LAB**: Designed to mimic human vision. Useful for color balance and luminance corrections.
- **YCrCb**: Separates Luminance ($Y$) from Chrominance ($Cr, Cb$). Commonly used in skin detection and video compression.

Refer to [image_Color_Space_Conversion.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/1%20Image%20Basic/2%20color%20space%20conversion/image_Color_Space_Conversion.py) and [image_grayscale.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/1%20Image%20Basic/2%20color%20space%20conversion/image_grayscale.py):
```python
import cv2

img = cv2.imread("dog.jpg")

# BGR to Grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# BGR to RGB (Matplotlib display compatibility)
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# BGR to HSV (Ideal for color isolation)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
```

#### Color Space Summary Table
| Conversion | Target Space | Typical Use Cases |
| :--- | :--- | :--- |
| **BGR $\to$ RGB** | RGB | Displaying images correctly in external libraries like Matplotlib. |
| **BGR $\to$ Grayscale** | Mono / Intensity | Edge detection, thresholding, and general computational efficiency. |
| **BGR $\to$ HSV** | Hue, Saturation, Value | Object detection by color tracking (isolates chrominance from brightness). |
| **BGR $\to$ LAB**| Lightness, A, B | Luminance adjustments and color balance correction. |
| **BGR $\to$ YCrCb** | Luma, Chroma-Red, Chroma-Blue | Skin-tone detection, face tracking, and compression pipelines. |

---

### 6. Image Resizing & Interpolation
Changing the dimensions of an image requires scaling. Because you are changing the size of the pixel grid, OpenCV must determine how to calculate the values of the new pixels. This process is called **interpolation**.

#### Code Implementations
Refer to [Nearest_Neighbor.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/1%20Image%20Basic/3%20Image%20Resizing/Nearest_Neighbor.py), [Bilinear.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/1%20Image%20Basic/3%20Image%20Resizing/Bilinear.py), and [Bicubic.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/1%20Image%20Basic/3%20Image%20Resizing/Bicubic.py):
```python
import cv2

img = cv2.imread("Dog.jpg")

# 1. Direct Resize (Upscale/Downscale to fixed dimensions)
resized_fixed = cv2.resize(img, (800, 800), interpolation=cv2.INTER_LINEAR)

# 2. Scale-Factor Resize (Preserves original aspect ratio)
# Setting dimension to None, and scaling width (fx) and height (fy) by 50%
resized_ratio = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
```

#### Interpolation Methods Comparison
- **`cv2.INTER_NEAREST`**: Fastest method. It selects the value of the nearest pixel in the original image. However, it results in jagged, pixelated results (best for pixel art).
- **`cv2.INTER_LINEAR`**: Bilinear interpolation. It interpolates pixel values linearly in 2D space. Good balance of speed and quality. This is the **default method** in OpenCV.
- **`cv2.INTER_AREA`**: Best for **downscaling** (shrinking). It uses pixel area relation, preventing aliasing effects.
- **`cv2.INTER_CUBIC`**: Bicubic interpolation ($4 \times 4$ neighborhood). Slow but generates smooth, high-quality boundaries when **upscaling** (zooming).

| Objective | Recommended Interpolation Method | Key Attribute |
| :--- | :--- | :--- |
| **Downscaling** (Shrinking) | `cv2.INTER_AREA` | Prevents aliasing and preserves sharpness. |
| **Upscaling** (Expanding) | `cv2.INTER_CUBIC` | Slow but produces high-quality details. |
| **General Purpose** | `cv2.INTER_LINEAR` | Fast, standard linear scaling. |
| **High Speed (Low Quality)** | `cv2.INTER_NEAREST` | No calculation; produces blocky, pixelated output. |

---

### 7. Image Normalization
Image pixels are stored as integers from `0` to `255`. High-value integers can cause mathematical instability or slow down training in Machine Learning algorithms. **Normalization** scales pixel values into a standard, smaller range (usually `[0, 1]` or `[-1, 1]`).

Refer to [image_norm.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/1%20Image%20Basic/4%20Image%20Normalization/image_norm.py):
```python
import cv2
import numpy as np

img = cv2.imread("Dog.jpg")

# 1. Simple Float Scaling (Scales BGR values to [0.0, 1.0])
norm_simple = img / 255.0

# 2. OpenCV Min-Max Normalization
# Dynamic range mapping: maps the minimum pixel value in the image to 0, and the maximum to 1
norm_minmax = cv2.normalize(img, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)

# 3. Manual Range Clipping (Useful for depth cameras or custom sensors)
min_val, max_val = 0.2, 8.0
norm_manual = (img - min_val) / (max_val - min_val)
norm_manual = np.clip(norm_manual, 0, 1)  # Ensure values remain strictly in [0, 1]
```

#### Why Normalize?
- **Accelerated Convergence**: Helps Optimization Algorithms (like Gradient Descent) find global minima faster.
- **Stability**: Prevents vanishing/exploding gradients during training.
- **Uniformity**: Standards inputs across varying sensors and lighting configurations.

---

### 8. Image Thresholding
Thresholding converts a grayscale image into a binary image (consisting of only black and white values). This process is useful for separating foreground objects from the background.

$$\text{Pixel Output} = \begin{cases} \text{White (255)} & \text{if } f(x,y) > T \\ \text{Black (0)} & \text{otherwise} \end{cases}$$

Refer to [Binary_Thresholding.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/1%20Image%20Basic/5%20Thresholding/Binary_Thresholding.py) and [Adaptive_Thresholding.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/1%20Image%20Basic/5%20Thresholding/Adaptive_Thresholding.py):

#### Thresholding Methods
1. **Simple Thresholding (`cv2.THRESH_BINARY`)**: Applies a global cutoff value. Any pixel higher than the threshold is marked white; the rest are marked black.
2. **Binary Inverse (`cv2.THRESH_BINARY_INV`)**: Reverses the simple thresholding output. Bright areas become black, and dark areas become white.
3. **Truncate (`cv2.THRESH_TRUNC`)**: Limits bright pixels to the threshold value while keeping dark pixels unchanged.
4. **Tozero (`cv2.THRESH_TOZERO`)**: Sets all pixels below the threshold to black ($0$) while leaving pixels above the threshold unchanged.
5. **Adaptive Thresholding (`cv2.adaptiveThreshold`)**: Instead of a global threshold, it calculates local thresholds for small pixel neighborhoods ($11 \times 11$). This is ideal for images with uneven lighting or shadows.
6. **Otsu's Thresholding (`cv2.THRESH_OTSU`)**: Automatically analyzes the image histogram and finds the mathematically optimal global threshold between foreground and background.

```python
import cv2

# Read image in grayscale mode (required for thresholding)
gray_img = cv2.imread("Dog.jpg", 0)

# Global Simple Thresholding (127 threshold value, 255 max value)
_, thresh_binary = cv2.threshold(gray_img, 127, 255, cv2.THRESH_BINARY)

# Otsu's Automatic Thresholding (threshold value set to 0, automatically calculated)
_, thresh_otsu = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# Adaptive Thresholding (computes local thresholds using Gaussian windows)
thresh_adaptive = cv2.adaptiveThreshold(gray_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
```

---

## Chapter 2: Image Transformations

### 1. Geometric Transformations
Geometric transformations modify the spatial coordinates of pixels, allowing you to reposition, rotate, or alter the perspective of an image.

Refer to [1_Translation.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/3%20Image%20Transformation/1%20Geometric%20Transformations/1_Translation.py), [2_Scaling.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/3%20Image%20Transformation/1%20Geometric%20Transformations/2_Scaling.py), and [3_Rotation.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/3%20Image%20Transformation/1%20Geometric%20Transformations/3_Rotation.py):

#### Translation (Shifting)
Translation shifts an image along the X and Y axes. The translation matrix $M$ is defined as:

$$M = \begin{bmatrix} 1 & 0 & t_x \\ 0 & 1 & t_y \end{bmatrix}$$

- $t_x$: Shift amount on the X-axis (right if positive, left if negative).
- $t_y$: Shift amount on the Y-axis (down if positive, up if negative).

```python
import cv2
import numpy as np

img = cv2.imread("Dog.jpg")
h, w = img.shape[:2]

# Define translation matrix (shift 100 pixels right, 50 pixels down)
matrix = np.float32([[1, 0, 100], [0, 1, 50]])

# Apply transformation using warpAffine
translated = cv2.warpAffine(img, matrix, (w, h))
```

#### Rotation
To rotate an image, OpenCV calculates a rotation matrix using the center of rotation, angle in degrees, and scale factor:
```python
center = (w // 2, h // 2)

# Generate rotation matrix (rotate 45 degrees counter-clockwise, keep same scale = 1)
rot_matrix = cv2.getRotationMatrix2D(center, 45, 1.0)

# Apply rotation
rotated = cv2.warpAffine(img, rot_matrix, (w, h))
```

---

### 2. Filtering & Smoothing
Images contain noise (random variations in brightness or color). Filters smooth out noise by calculating new pixel values based on neighboring pixels.

Refer to [1_Gaussian.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/3%20Image%20Transformation/2%20Filtering%20%26%20Smoothing/1_Gaussian.py), [2_Median_Blur.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/3%20Image%20Transformation/2%20Filtering%20%26%20Smoothing/2_Median_Blur.py), and [3_Bilateral_Filter.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/3%20Image%20Transformation/2%20Filtering%20%26%20Smoothing/3_Bilateral_Filter.py):

- **Gaussian Blur (`cv2.GaussianBlur`)**: Uses a Gaussian kernel to calculate a weighted average of surrounding pixels. Closer pixels have a higher weight. Excellent for reducing general high-frequency noise.
- **Median Blur (`cv2.medianBlur`)**: Replaces each pixel value with the median value of all pixels in its neighborhood. Very effective for removing **salt-and-pepper noise** (white/black speckles) without blurring edges as much as Gaussian blur.
- **Bilateral Filter (`cv2.bilateralFilter`)**: Performs edge-preserving smoothing. It uses two Gaussian distributions: one based on spatial distance and one based on color difference. This ensures areas of uniform color are smoothed, but sharp borders (edges) are preserved.

```python
import cv2

# Gaussian Blur (requires odd kernel size, e.g., 5x5)
gaussian_blur = cv2.GaussianBlur(img, (5, 5), 0)

# Median Blur (requires odd integer neighborhood size, e.g., 5)
median_blur = cv2.medianBlur(img, 5)

# Bilateral Filter (diameter=9, sigmaColor=75, sigmaSpace=75)
bilateral = cv2.bilateralFilter(img, 9, 75, 75)
```

---

### 3. Morphological Operations
Morphological operations are shape-based operations applied to binary images. They use a structural element (called a **kernel**) to clean up shapes, remove noise, or fill gaps.

Refer to [1_Erosion.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/3%20Image%20Transformation/3%20Morphological%20Operations/1_Erosion.py), [2_Dilation.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/3%20Image%20Transformation/3%20Morphological%20Operations/2_Dilation.py), [3_opening.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/3%20Image%20Transformation/3%20Morphological%20Operations/3_opening.py), and [4_closing.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/3%20Image%20Transformation/3%20Morphological%20Operations/4_closing.py):

#### The 4 Core Morphological Operations
1. **Erosion (`cv2.erode`)**: Shrinks the boundary of foreground objects. A pixel is kept white only if all pixels under the kernel are white. This is useful for removing small white noise dots and separating touching objects.
2. **Dilation (`cv2.dilate`)**: Expands the boundary of foreground objects. If at least one pixel under the kernel is white, the output pixel becomes white. This is useful for filling holes and connecting broken parts of an object.
3. **Opening (`cv2.MORPH_OPEN`)**: **Erosion followed by Dilation**. It erodes away small noise particles, and then dilates back the remaining larger foreground objects to their original size.
4. **Closing (`cv2.MORPH_CLOSE`)**: **Dilation followed by Erosion**. It dilates to merge gaps and fill interior holes, and then erodes back the outer boundaries to maintain the original shape.

```python
import cv2

# Define a 3x3 structuring element (kernel)
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

# Erosion
erosion = cv2.erode(img, kernel, iterations=1)

# Dilation
dilation = cv2.dilate(img, kernel, iterations=1)

# Opening (Noise reduction)
opening = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)

# Closing (Hole filling)
closing = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
```

#### Morphological Analogy Summary
| Operation | Sequence | Real-World Analogy | Primary Use Case |
| :--- | :--- | :--- | :--- |
| **Erosion** | Erosion | Scrubbing borders off an object. | Deleting small speckles of noise. |
| **Dilation** | Dilation | Blowing up a balloon. | Fusing disconnected segments. |
| **Opening** | Erode $\to$ Dilate | Sweeping dust off the floor. | Eliminating background noise without shrinking shapes. |
| **Closing** | Dilate $\to$ Erode | Filling cracks in concrete. | Sealing internal gaps/holes in objects. |

---

### 4. Intensity Transformations
Intensity transformations alter individual pixel values to adjust image contrast or brightness.

Refer to [Histogram_Equalization.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/3%20Image%20Transformation/4%20Intensity%20Transformation/Histogram_Equalization.py):

#### Histogram Equalization
A histogram plots the distribution of pixel intensities (from `0` to `255`).
- In **low-contrast** images (either very dark or very bright), intensities are bunched together in a narrow band.
- **Histogram Equalization** spreads out this band across the entire intensity range, increasing contrast.

```python
import cv2

# Equalize grayscale image
gray_img = cv2.imread("Dog.jpg", 0)
equalized = cv2.equalizeHist(gray_img)
```

---

## Chapter 3: Feature Detection & Description

### 1. Introduction to Features
In Computer Vision, a **feature** is a distinctive, recognizable part of an image that contains important information.
- **Edges**: Sudden boundaries where color or intensity changes abruptly.
- **Corners**: The intersection points where two edges meet. Corners are highly unique because they can be localized in both X and Y directions.
- **Keypoints**: Distinct spatial locations in an image (e.g., eye corners, nose tip in facial recognition).

---

### 2. Edge Detection Operators
Edges are detected by calculating spatial changes (gradients) in pixel values.

Refer to edge detection implementations: [1_Sobel_method.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/2%20Feature%20Detection/1%20Edge%20Detection/1_Sobel_method.py), [2_Prewitt_Operator.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/2%20Feature%20Detection/1%20Edge%20Detection/2_Prewitt_Operator.py), [3_roberts_cross_operator.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/2%20Feature%20Detection/1%20Edge%20Detection/3_roberts_cross_operator.py), [4_Laplacian_Operator.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/2%20Feature%20Detection/1%20Edge%20Detection/4_Laplacian_Operator.py), and [5_canny_edge_detector.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/2%20Feature%20Detection/1%20Edge%20Detection/5_canny_edge_detector.py):

- **Sobel Operator**: Computes gradients along the X axis (vertical edges) and Y axis (horizontal edges) independently using first-order derivatives. These are combined using their magnitude: $\sqrt{S_x^2 + S_y^2}$.
- **Prewitt Operator**: Similar to Sobel, but uses simpler kernel values without weights.
- **Roberts Cross Operator**: A quick first-order derivative calculation on diagonal directions.
- **Laplacian Operator**: Uses second-order derivatives to find edges in all directions at once. It is fast, but highly sensitive to noise.
- **Canny Edge Detector**: A multi-stage edge detection pipeline.

#### The 5-Step Canny Pipeline
1. **Noise Reduction**: Applies a Gaussian filter to smooth the image and remove high-frequency noise.
2. **Gradient Calculation**: Computes the intensity gradients along the X and Y axes using a Sobel operator.
3. **Non-Maximum Suppression**: Thin out the edges. It checks each pixel and keeps only local maxima, setting the rest to zero.
4. **Double Thresholding**: Classifies remaining pixels as potential edges based on two thresholds:
   - Pixel gradient $>$ **Strong threshold**: Kept.
   - Pixel gradient $<$ **Weak threshold**: Discarded.
   - Weak threshold $\leq$ Pixel gradient $\leq$ Strong threshold: Marked as a candidate edge.
5. **Hysteresis Edge Tracking**: Finalizes candidate edges. Candidate edges are kept only if they are connected to a strong edge.

```python
import cv2

gray = cv2.imread("Dog.jpg", 0)

# Sobel Gradient (depth CV_64F, dx=1, dy=0 for vertical edges)
sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
sobel_combined = cv2.convertScaleAbs(cv2.magnitude(sobel_x, sobel_y))

# Laplacian Edge Detection
laplacian = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_64F))

# Canny Edge Detection (100 = weak threshold, 200 = strong threshold)
canny_edges = cv2.Canny(gray, 100, 200)
```

---

### 3. Corner & Keypoint Detection
Unlike edges, which can slip when tracked, corners provide unique coordinates for matching.

Refer to [1_Harris_Corner_Detector.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/2%20Feature%20Detection/2%20Corner%20%26%20Keypoint%20Detection/1_Harris_Corner_Detector.py), [2_Shi_Tomasi_Corner_Detector.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/2%20Feature%20Detection/2%20Corner%20%26%20Keypoint%20Detection/2_Shi_Tomasi_Corner_Detector.py), and [3_FAST.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/2%20Feature%20Detection/2%20Corner%20%26%20Keypoint%20Detection/3_FAST.py):

- **Harris Corner Detector (`cv2.cornerHarris`)**: Uses a sliding window and mathematical gradients to find regions with large variations in all directions. It calculates a corner response score for each pixel.
- **Shi-Tomasi Corner Detector (`cv2.goodFeaturesToTrack`)**: An improvement over Harris. Instead of a complex score calculation, it uses the minimum eigenvalues of the gradient matrix ($\min(\lambda_1, \lambda_2)$) to pick the strongest, most stable corners.
- **FAST (Features from Accelerated Segment Test)**: Designed for real-time systems. Instead of complex mathematical derivatives, it analyzes a circle of 16 pixels surrounding the target pixel. If a set of consecutive pixels are all brighter or darker than the center, it marks it as a keypoint.

```python
import cv2
import numpy as np

img = cv2.imread("Dog.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 1. Harris Corner Detection
dst = cv2.cornerHarris(gray, blockSize=2, ksize=3, k=0.04)
# Mark detected corners in Red
img[dst > 0.01 * dst.max()] = [0, 0, 255]

# 2. Shi-Tomasi Corner Detection
corners = cv2.goodFeaturesToTrack(gray, maxCorners=100, qualityLevel=0.01, minDistance=10)
corners = np.intp(corners)
for pt in corners:
    x, y = pt.ravel()
    cv2.circle(img, (x, y), 5, (0, 255, 0), -1)

# 3. FAST Keypoint Detector
fast = cv2.FastFeatureDetector_create()
keypoints = fast.detect(gray, None)
img_fast = cv2.drawKeypoints(img, keypoints, None, color=(0, 255, 0))
```

#### Keypoint Detectors Comparison
| Method | Processing Speed | Accuracy & Stability | Primary Use Case |
| :--- | :--- | :--- | :--- |
| **Harris** | Medium | Good | Core baseline corner matching. |
| **Shi-Tomasi** | Medium | Excellent | Tracking (e.g., Kanade-Lucas-Tomasi tracker). |
| **FAST** | Very Fast | Medium | Real-time applications, mobile, and robotics. |

---

### 4. Feature Descriptors
Once you detect keypoints, you need a way to describe them numerically so they can be matched across different images. A **Feature Descriptor** acts like a fingerprint, representing the local pixel pattern around a keypoint as a vector of numbers.

Refer to [1_SIFT.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/2%20Feature%20Detection/3%20Feature%20Descriptors/1_SIFT.py), [2_ORB.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/2%20Feature%20Detection/3%20Feature%20Descriptors/2_ORB.py), [3_SURF.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/2%20Feature%20Detection/3%20Feature%20Descriptors/3_SURF.py), and [4_BRIEF.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/2%20Feature%20Detection/3%20Feature%20Descriptors/4_BRIEF.py):

- **SIFT (Scale-Invariant Feature Transform)**: The gold standard for classic descriptors. It is invariant to scale changes (zoom), rotation, and illumination.
- **SURF (Speeded-Up Robust Features)**: A faster version of SIFT using box filters, but patented.
- **ORB (Oriented FAST and Rotated BRIEF)**: An open-source, patent-free, and fast alternative developed by OpenCV. It combines FAST keypoints and BRIEF descriptors with added orientation handling.
- **BRIEF (Binary Robust Independent Elementary Features)**: A binary descriptor that is very fast to compute and match, but lacks rotation invariance.

#### The 4 SIFT Steps
1. **Scale-space Extrema Detection**: Simulates looking at the image at different zoom levels (using octaves of Gaussian blur) to find points that are stable across all scales.
2. **Keypoint Localization**: Discards unstable keypoints located along edges or areas with low contrast.
3. **Orientation Assignment**: Calculates dominant gradient directions for each keypoint, making them invariant to rotation.
4. **Keypoint Descriptor Generation**: Measures local gradient magnitudes and orientations, converting them into a 128-dimensional vector.

```python
import cv2

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# SIFT Descriptor
sift = cv2.SIFT_create()
sift_keypoints, sift_descriptors = sift.detectAndCompute(gray, None)

# ORB Descriptor
orb = cv2.ORB_create()
orb_keypoints, orb_descriptors = orb.detectAndCompute(gray, None)
```

---

## Chapter 4: End-to-End Computer Vision Pipeline

Classical computer vision applications integrate these concepts into an end-to-end processing pipeline. Below is an architectural overview of how the pipeline in [cv_pipeline.py](file:///c:/Users/narut/OneDrive/Desktop/Image%20processing/4%20CV%20pipeline/cv_pipeline.py) compiles these components to classify images.

```mermaid
graph TD
    A[Image Acquisition] --> B[Image Preprocessing]
    B --> B1[Resize 224x224]
    B1 --> B2[Convert to Gray]
    B2 --> B3[Gaussian Blur]
    B3 --> B4[Normalize to 0-1]
    B4 --> B5[Binary Threshold]
    B5 --> B6[Histogram Equalization]
    
    B6 --> C[Feature Extraction]
    C --> C1[Canny Edge Detection]
    C1 --> C2[FAST Keypoints]
    C2 --> C3[SIFT Local Descriptors]
    C2 --> C4[HOG Shape Descriptors]
    
    C3 & C4 --> D[Feature Representation]
    D --> D1[BOVW Visual Words Clustering]
    D1 --> D2[Concatenate SIFT & HOG Vectors]
    D2 --> D3[StandardScaler Normalization]
    
    D3 --> E[Classifier Model]
    E --> E1[K-Nearest Neighbors Training]
    E1 --> F[Evaluation & Testing]
```

### Pipeline Workflow Walkthrough

1. **Image Acquisition & Input**: Images are loaded from file paths using `cv2.imread`.
2. **Image Preprocessing**:
   - Resizing to standard dimensions (`224x224`) for consistent feature vector lengths.
   - Conversion to Grayscale to strip color variance and focus on shapes.
   - Noise filtering using a Gaussian Blur.
   - Normalizing pixels into the range `[0.0, 1.0]`.
   - Thresholding to extract binary profiles.
   - Histogram Equalization to adjust image contrast.
3. **Feature Extraction**:
   - Applying Canny Edge detection.
   - Detecting keypoints using the FAST detector.
   - Extracting local texture information with SIFT descriptors.
   - Extracting structural shapes with HOG (Histogram of Oriented Gradients) descriptors.
4. **Feature Representation**:
   - Generating a Bag of Visual Words (BOVW) representation by clustering SIFT descriptors.
   - Concatenating shape descriptors (HOG) and texture descriptors (SIFT) into a single feature vector.
   - Scaling the feature vectors using `StandardScaler` to ensure zero mean and unit variance.
5. **Model Training**:
   - Fitting the normalized features into a K-Nearest Neighbors (KNN) classification model.
6. **Evaluation & Testing**:
   - Validating classifications using accuracy, precision, and recall metrics.
