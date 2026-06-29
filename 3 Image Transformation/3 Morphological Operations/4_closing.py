
import cv2

img = cv2.imread('Dog.jpg', 0)  # Read the image in grayscales

closing = cv2.morphologyEx(img, cv2.MORPH_CLOSE, None)  # Apply closing

# Display the original, closing, and opening images
cv2.imshow('Original Image', img)
cv2.imshow('Closing Image', closing)
cv2.waitKey(0)
cv2.destroyAllWindows()