# Median Blur
# 👉 Ye image smoothing technique hai
# 👉 BUT Gaussian se different hai

import cv2

img = cv2.imread("Dog.jpg")

median_blur = cv2.medianBlur(img, 5)

# cv2.medianBlur(img, 3)  # light effect
# cv2.medianBlur(img, 5)  # medium
# cv2.medianBlur(img, 9)  # strong smoothing

# ✔ Must be odd number (3,5,7,9...)

cv2.imshow("Median Blur", median_blur)

cv2.waitKey(0)
cv2.destroyAllWindows()