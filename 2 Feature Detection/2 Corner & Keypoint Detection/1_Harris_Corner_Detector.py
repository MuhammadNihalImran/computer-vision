# Harris Corner Detector kya karta hai?

# Harris algorithm image me:
# 👉 important corners find karta hai
# Aur un points ko mark karta hai.

# Harris ka output
# Harris har pixel ko score deta hai:
# High score = corner
# Low score = normal

import cv2

img = cv2.imread('Dog.jpg')  # Keep a color copy for marking corners
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # Read the image in grayscale

# Harris corner detection
corners = cv2.cornerHarris(gray, 2, 3, 0.04)

# Dilate the corners to enhance them
corners = cv2.dilate(corners, None)

# Threshold to mark the corners
img[corners > 0.01 * corners.max()] = [0,0,255]

# Display the results
cv2.imshow('Harris Corners', img)
cv2.waitKey(0)
cv2.destroyAllWindows()