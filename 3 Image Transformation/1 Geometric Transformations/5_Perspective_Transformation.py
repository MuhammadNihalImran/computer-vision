# Ye image ko 3D perspective jaisa effect deta hai

# Matlab:
# door se cheez chhoti
# paas se badi
# angle change hone par shape distort hota hai

import cv2
import numpy as np

img = cv2.imread("Dog.jpg")

pts1 = np.float32([
    [56,65],
    [368,52],
    [28,387],
    [389,390]
])

pts2 = np.float32([
    [0,0],
    [300,0],
    [0,300],
    [300,300]
])

matrix = cv2.getPerspectiveTransform(pts1, pts2)

result = cv2.warpPerspective(img, matrix, (300,300))

cv2.imshow("Original", img)
cv2.imshow("Perspective", result)

cv2.waitKey(0)
cv2.destroyAllWindows()