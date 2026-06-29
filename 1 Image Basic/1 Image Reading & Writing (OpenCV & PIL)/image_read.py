# 1. Image Reading (Image ko computer me lana)
import cv2

img = cv2.imread("Dog.jpg")

cv2.imshow("My Image", img)

cv2.waitKey(0)

cv2.destroyAllWindows()