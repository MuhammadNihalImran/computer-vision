# Affine =  “image ko rubber sheet ki tarah kheench do”

import cv2
import numpy as np

img=cv2.imread('Dog.jpg') # return (height, width, channels)

rows,cols=img.shape[:2] # retun (height, width)

pts1 = np.float32([[50,50],[200,50],[50,200]])
pts2 = np.float32([[10,100],[200,50],[100,250]])

matrixc = cv2.getAffineTransform(pts1,pts2)

result = cv2.warpAffine(img,matrixc,(cols,rows))

# Meaning:
# pts1 = 3 points of original image
# pts2 = 3 points of transformed image
# getAffineTransform = transformation matrix create 

#Display
cv2.imshow('Original',img)
cv2.imshow('Result',result)
cv2.waitKey(0)
cv2.destroyAllWindows()