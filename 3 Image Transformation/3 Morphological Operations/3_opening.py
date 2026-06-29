
import cv2

img = cv2.imread('Dog.jpg', 0)  # Read the image in grayscales

opening = cv2.morphologyEx(img, cv2.MORPH_OPEN, None)  # Apply opening

# Display the original, closing, and opening images
cv2.imshow('Original Image', img)
cv2.imshow('Opening Image', opening)
cv2.waitKey(0)
cv2.destroyAllWindows()