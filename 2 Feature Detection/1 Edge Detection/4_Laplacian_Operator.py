#Laplacian Operator
import cv2
import numpy as np

img = cv2.imread('Dog.jpg', 0)  # Read the image in grayscale

# Apply Laplacian operator
laplacian = cv2.Laplacian(img, cv2.CV_64F)
laplacian = cv2.convertScaleAbs(laplacian)  # Convert to uint8

# Display the results
cv2.imshow('Original Image', img)
cv2.imshow('Laplacian Edge Detection', laplacian)
cv2.waitKey(0)
cv2.destroyAllWindows()




# Why Laplacian powerful? 🤔

# ✔ All directions cover karta hai
# ✔ Fast
# ✔ Simple formula

# But problem 👎

# ❌ Noise ke liye sensitive
# ❌ Blurry images me confusion