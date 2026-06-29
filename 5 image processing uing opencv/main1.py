import cv2
import numpy as np

img = np.zeros((512, 512, 3), np.uint8) # create a black image

# Rectangle
# (image, start_point, end_point, color, thickness)
img_rectangle = cv2.rectangle(img, pt1=(100, 100), pt2=(300, 300), color=(255, 0, 0), thickness=-1) # -1 say fill hojye ga

# Circle
# (image, center_coordinates, radius, color, thickness)
img_circle = cv2.circle(img, center=(300, 300), radius=100, color=(0, 255, 0), thickness=5)

# line
# (image, start_point, end_point, color, thickness)
img_line = cv2.line(img, pt1=(50, 50), pt2=(400, 400), color=(0, 0, 255), thickness=2)

# TEXT
# (image, text, start_point, font, fontScale, color, thickness)
img_text = cv2.putText(img, text='OpenCV', org=(10, 200), fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=4, color=(255, 255, 255), thickness=2)
cv2.imshow('Rectangle', img_rectangle)
# cv2.imshow('Circle', img_circle)
# cv2.imshow('Line', img_line)
cv2.waitKey(0)
cv2.destroyAllWindows()