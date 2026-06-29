import cv2

img = cv2.imread("image.jpg")

blur = cv2.GaussianBlur(
    img,
    (5,5),
    0
)


# blur1 = cv2.GaussianBlur(img, (3,3), 0)
# blur2 = cv2.GaussianBlur(img, (7,7), 0)
# blur3 = cv2.GaussianBlur(img, (11,11), 0)

cv2.imshow("Gaussian Blur", blur)

cv2.waitKey(0)
cv2.destroyAllWindows()