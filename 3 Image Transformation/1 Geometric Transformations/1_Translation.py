# translation 
import cv2
import numpy as np

img = cv2.imread('Dog.jpg')
rows, cols = img.shape[:2]

# 1 Left Translation  tx = -200   # x movement and ty = 0    # y movement
# 2 Right Translation  tx = 200   # x movement and ty = 0    # y movement
# 3 Up Translation  tx = 0 and ty = -80    
# 4 Down Translation  tx = 0 and ty = 80    
# 5 right and down Translation tx = 200 and ty = 80    
# 6 left and up Translation tx = -200 and ty = -80   


tx = 0   # x movement 
ty = 200  # y movement 

matrix = np.float32([
    [1,0,tx],
    [0,1,ty]
])

translated = cv2.warpAffine(img, matrix, (cols, rows))
cv2.imshow('Original', img)
cv2.imshow('Translated', translated)
cv2.waitKey(0)
cv2.destroyAllWindows()