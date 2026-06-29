# Bilateral Filter kya hota hai?

# 👉 Ye advanced smoothing filter hai
# 👉 Gaussian + edge preservation ka combination

import cv2

img = cv2.imread("Dog.jpg")

bilateral_filter = cv2.bilateralFilter(img, 9, 75, 75)

# cv2.bilateralFilter(img, d, sigmaColor, sigmaSpace)
# | Use case         | values         |
# | ---------------- | -------------- |
# | light smoothing  | (5, 50, 50)    |
# | medium           | (9, 75, 75)    |
# | strong smoothing | (15, 100, 100) |


cv2.imshow("Bilateral Filter", bilateral_filter)

cv2.waitKey(0)
cv2.destroyAllWindows()