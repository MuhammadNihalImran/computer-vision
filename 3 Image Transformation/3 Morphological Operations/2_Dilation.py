# Dilation = expand 
import cv2 

img = cv2.imread('Dog.jpg', 0)  # Read the image in grayscale

dilation = cv2.dilate(img, None, iterations=1)  # Apply dilation

# Display the original and dilated images
cv2.imshow('Original Image', img)
cv2.imshow('Dilated Image', dilation)
cv2.waitKey(0)
cv2.destroyAllWindows()