# Problem:

# 👉 har image me lighting different hoti hai

# Example:

# left side dark 🌑
# right side bright ☀️

# Simple threshold fail ho jata hai ❌

# Adaptive solution:

# Computer bolta hai:

# 👉 “main har area ka alag threshold use karunga”

import cv2

img = cv2.imread("Dog_copy.jpg", 0)  # 0 means grayscale

adaptive_thresh = cv2.adaptiveThreshold(
    img, 
    255, 
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
    cv2.THRESH_BINARY, 
    11, 
    2
    )


cv2.imshow("Original Image", img)
cv2.imshow("Adaptive Thresholded Image", adaptive_thresh)
cv2.waitKey(0)
cv2.destroyAllWindows()