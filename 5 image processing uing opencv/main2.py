import cv2
import numpy as np

# img = np.zeros((512, 512, 3), np.uint8) # create a black image
img = cv2.imread('Dog.jpg')

# def draw(event, x, y, flags, param):
#     print(event, x, y)
#     if event == 1: # left mouse button click
#         cv2.circle(img, center=(x, y), radius=50, color=(0, 0, 255), thickness=-1)

flag = False
ix = 0
iy = 0

# def draw(event, x, y, flags, param):
#     global flag, ix, iy
#     if event == 1: # cv2.EVENT_LBUTTONDOWN
#         flag = True
#         ix = x
#         iy = y
#     elif event == 4: # cv2.EVENT_LBUTTONUP
#         flag = False
#         cv2.rectangle(img, pt1=(ix, iy), pt2=(x, y), color=(0, 255, 255), thickness=2)

def crop(event, x, y, flags, param):
    global flag, ix, iy
    if event == 1: # cv2.EVENT_LBUTTONDOWN
        flag = True
        ix = x
        iy = y
    elif event == 4: # cv2.EVENT_LBUTTONUP
        flag = False
        cv2.rectangle(img, pt1=(ix, iy), pt2=(x, y), color=(0, 255, 255), thickness=2)
        cropped_img = img[iy:y, ix:x]
        cv2.imshow('Cropped Image', cropped_img)

cv2.namedWindow(winname='Image')
cv2.setMouseCallback('Image', crop)

while True:
    cv2.imshow('Image', img)
    if cv2.waitKey(1) & 0xFF == ord('x'):
        break

cv2.destroyAllWindows()