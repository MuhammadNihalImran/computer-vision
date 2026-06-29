# 👉 “jo sabse kareeb pixel hai, usi ka value copy kar do”

import cv2

img = cv2.imread("Dog_copy.jpg")

resize = cv2.resize(img,(300,300),interpolation=cv2.INTER_NEAREST)

cv2.imshow("My Image", img)
cv2.imshow("Resized Image", resize)
cv2.waitKey(0)
cv2.destroyAllWindows()