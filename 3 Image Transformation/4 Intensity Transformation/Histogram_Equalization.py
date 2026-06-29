import cv2

img = cv2.imread('Dog.jpg', 0)  # Read the image in grayscale

# Apply histogram equalization
equalized_img = cv2.equalizeHist(img)

cv2.imshow('Original Image', img)
cv2.imshow('Equalized Image', equalized_img)
cv2.waitKey(0)
cv2.destroyAllWindows()