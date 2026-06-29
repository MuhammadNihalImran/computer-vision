# Computer ab:

# 👉 16 nearby pixels consider karta hai
# 👉 smart curve banata ha

import cv2

img = cv2.imread("Dog_copy.jpg")

resize = cv2.resize(img,(300,300),interpolation=cv2.INTER_CUBIC)

cv2.imshow("My Image", img)
cv2.imshow("Resized Image", resize)
cv2.waitKey(0)
cv2.destroyAllWindows()

