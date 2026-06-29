import cv2
import numpy as np

img = cv2.imread('Dog.jpg', 0)  # Read the image in grayscale

# Define Prewitt kernels
prewitt_x = np.array([[1, 0, -1],
                       [1, 0, -1],
                          [1, 0, -1]], dtype=np.float32)

prewitt_y = np.array([[1, 1, 1],
                          [0, 0, 0],
                          [-1, -1, -1]], dtype=np.float32)

# Apply Prewitt operator in the x direction
prewitt_x_result = cv2.filter2D(img, cv2.CV_64F, prewitt_x)

# Apply Prewitt operator in the y direction
prewitt_y_result = cv2.filter2D(img, cv2.CV_64F, prewitt_y)

# Combine the gradients
prewitt_combined = cv2.magnitude(prewitt_x_result, prewitt_y_result)

# Convert the result to uint8
prewitt_combined = cv2.convertScaleAbs(prewitt_combined)

# Display the results
cv2.imshow('Original Image', img)
cv2.imshow('Prewitt X', prewitt_x_result)
cv2.imshow('Prewitt Y', prewitt_y_result)
cv2.imshow('Prewitt Combined', prewitt_combined)
cv2.waitKey(0)
cv2.destroyAllWindows()


# Real life example 👶

# Sobel:

# 👨‍🏫 "Important pixels ko extra importance do"

# Prewitt:

# 👶 "Sab pixels ko equal treat karo"

# Prewitt ke Advantages:

# ✅ Simple
# ✅ Fast
# ✅ Easy implementation

# Disadvantages:

# ❌ Noise ke liye sensitive
# ❌ Sobel se thoda weak