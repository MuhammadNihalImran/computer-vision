import cv2
import numpy as np

img = cv2.imread('Dog.jpg', 0)  # Read the image in grayscale

# Define Roberts kernels
kernel_x = np.array([[1, 0],
                       [1, 0]], dtype=np.float32)

kernel_y = np.array([[0, 1],
                       [0, 1]], dtype=np.float32)

# Apply Roberts operator in the x direction
roberts_x = cv2.filter2D(img, -1, kernel_x)

# Apply Roberts operator in the y direction
roberts_y = cv2.filter2D(img, -1, kernel_y)

# Combine the gradients
edge = cv2.addWeighted(roberts_x, 0.5, roberts_y, 0.5, 0)

# Display the results
cv2.imshow('Original Image', img)
cv2.imshow('Roberts X', roberts_x)
cv2.imshow('Roberts Y', roberts_y)
cv2.imshow('Roberts Edge Detection', edge)
cv2.waitKey(0)
cv2.destroyAllWindows()


# Idea 👶

# Ye sirf diagonal pixels compare karta hai:

# Top-left ↘ Bottom-right
# Top-right ↙ Bottom-left