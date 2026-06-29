# Shi–Tomasi kya hai? 🤔

# 👉 “Better corner selection method”

# Simple rule:

# 👉 Sirf strongest corners lo
# 👉 weak ones ignore karo

# Easy idea 👶

# Socho tum ek class me ho:

# Harris = sab students ko select kar leta hai

# Shi–Tomasi = sirf top students select karta hai ⭐

# Mathematics idea (simple version)

# Har pixel ke liye 2 values hoti hain:

# change in X direction
# change in Y direction

# Harris:
# 👉 complex formula use karta hai

# Shi–Tomasi:
# 👉 simple rule use karta hai:

# min(eigenvalue1, eigenvalue2)

# Agar ye value badi hai:

# 👉 corner strong hai


import cv2
import numpy as np

img = cv2.imread('Dog.jpg')  # Keep a color copy for marking corners
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # Read the image in grayscale

# Shi-Tomasi corner detection
corners = cv2.goodFeaturesToTrack(
    gray, 
    maxCorners=100, 
    qualityLevel=0.01, 
    minDistance=10
    )

# Convert corners to integer coordinates
corners = np.intp(corners)

# Mark the corners on the original image
for corner in corners:
    x, y = corner.ravel()
    cv2.circle(img, (x, y), 5, (0, 255, 0), -1)

# Display the results
cv2.imshow('Shi-Tomasi Corners', img)
cv2.waitKey(0)
cv2.destroyAllWindows()