# Pehle socho 👶

# Tum ek light sensor ho:

# agar light > 100 → ON 💡
# agar light < 100 → OFF ❌

# Same concept images me use hota hai.

# Binary Thresholding ⚫⚪

# Matlab:

# 👉 image sirf 2 colors me convert ho jati hai

# Black (0)
# White (1 or 255)
# Example:
# pixel = 120
# threshold = 100

# 120 > 100 → WHITE
# pixel = 50
# 50 < 100 → BLACK

import cv2

img = cv2.imread("Dog_copy.jpg", 0)  # 0 means grayscale

ret, thresh = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY)

# | Value | Meaning      |
# | ----- | ------------ |
# | 100   | cutoff point |
# | 255   | white value  |
# | 0     | black value  |


cv2.imshow("Original Image", img)
cv2.imshow("Thresholded Image", thresh)
cv2.waitKey(0)
cv2.destroyAllWindows()