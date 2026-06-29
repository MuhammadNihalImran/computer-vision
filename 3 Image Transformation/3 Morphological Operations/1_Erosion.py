# Erosion
import cv2
import numpy as np

img = cv2.imread('Dog.jpg', 0)  # Read the image in grayscale
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))  # Define a 5x5 kernel of ones
erosion = cv2.erode(img, kernel, iterations=1)  # Apply erosion

# Display the original and eroded images
cv2.imshow('Original Image', img)
cv2.imshow('Eroded Image', erosion)
cv2.waitKey(0)
cv2.destroyAllWindows()