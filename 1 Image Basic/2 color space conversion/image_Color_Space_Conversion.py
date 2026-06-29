import cv2 

img = cv2.imread("Dog.jpg")

rgb = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)

bgr = cv2.cvtColor(img,cv2.COLOR_RGB2BGR)

hsv = cv2.cvtColor(img,cv2.COLOR_BGR2HSV)

cv2.imshow("RGB Image", rgb)
cv2.imshow("BGR Image", bgr)
cv2.imshow("HSV Image", hsv)
# HSV = Hue, Saturation, Value
# 👉 colors detect karne ke kaam aata hai (red, green, etc.)

cv2.waitKey(0)
cv2.destroyAllWindows()

