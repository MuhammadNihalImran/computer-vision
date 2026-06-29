# Computer ab 4 nearest pixels dekhta hai:
# 👉 unka average le leta hai

import cv2

img = cv2.imread("Dog_copy.jpg")

resize = cv2.resize(img,(300,300),interpolation=cv2.INTER_LINEAR)

cv2.imshow("My Image", img)
cv2.imshow("Resized Image", resize)
cv2.waitKey(0)
cv2.destroyAllWindows()


# | Method           | Quality | Speed  | Use                  |
# | ---------------- | ------- | ------ | -------------------- |
# | Nearest Neighbor | Low     | Fast   | Simple tasks         |
# | Bilinear         | Medium  | Medium | Normal apps          |
# | Bicubic          | High    | Slow   | Professional editing |
