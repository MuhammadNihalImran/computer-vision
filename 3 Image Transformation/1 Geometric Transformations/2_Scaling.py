# Scaling = image ka size change
import cv2

img = cv2.imread('Dog.jpg')

# h, w = img.shape[:2]

# new_w = 400
# new_h = int(h * (new_w / w))

# resized = cv2.resize(img, (new_w, new_h))

# 1 Down Scaling  fx = 0.5   # x scaling and fy = 0.5   # y scaling
# 2 Up Scaling  fx = 2   # x scaling and fy = 2   # y scaling
fx = 0.6   # x scaling
fy = 0.6   # y scaling

resized = cv2.resize(img, None, fx=fx, fy=fy, interpolation=cv2.INTER_LINEAR)
cv2.imshow('Original', img)
cv2.imshow('Resized', resized)
cv2.waitKey(0)
cv2.destroyAllWindows()


# Resize mein tum control kar sakte ho:

# ⚙️ Size control
# fx, fy
# fixed width/height
# 🎯 Quality control
# INTER_LINEAR
# INTER_CUBIC
# INTER_AREA
# 📐 Shape control
# aspect ratio fix
# crop
# padding