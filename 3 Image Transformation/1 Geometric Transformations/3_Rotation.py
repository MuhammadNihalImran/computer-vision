# rotation = Image ko ghumana.
import cv2

img = cv2.imread('Dog.jpg')

(h,w)=img.shape[:2]
center=(w//2,h//2)
matrix=cv2.getRotationMatrix2D(
    center,
    -90,
    0.2
)

rotated=cv2.warpAffine(
    img,
    matrix,
    (w,h)
)

# Meaning:
# center = image ka middle point
# 45° rotation
# scale = 1 (same size)
# warpAffine = rotation apply

#Display
cv2.imshow('Original',img)
cv2.imshow('Rotated',rotated)   
cv2.waitKey(0)
cv2.destroyAllWindows()