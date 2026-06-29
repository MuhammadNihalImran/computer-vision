
import  cv2
import numpy as np

# Load an image from file
img = cv2.imread('Dog.jpg')

# imgBlue = img[:, :, 0]
# imgRed = img[:, :, 1]
# imgGreen = img[:, :, 2]

# new_img = np.hstack((imgBlue, imgRed, imgGreen)) # stack images horizontally
# cv2.imshow('Original Image', img)
# cv2.imshow('Blue Channel', imgBlue)
# cv2.imshow('Red Channel', imgRed)
# cv2.imshow('Green Channel', imgGreen)
# cv2.imshow('New Image', new_img)

# img_resize = cv2.resize(img, (500, 500))
# img_resize = cv2.resize(img, (img.shape[1]//2, img.shape[0]//2))
# print('Original Dimensions : ', img.shape)
# print('Resized Dimensions : ', img_resize.shape)
# cv2.imshow('Resized Image', img_resize)


# img_flip = cv2.flip(img, 0)
# cv2.imshow('Flipped Image', img_flip)

# img_crop = img[0:400, 0:400]
# cv2.imshow('Cropped Image', img_crop)
# cv2.imwrite('Cropped_Dog.jpg', img_crop) #save image

cv2.waitKey(0)
cv2.destroyAllWindows()