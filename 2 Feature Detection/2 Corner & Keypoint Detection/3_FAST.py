# FAST (Features from Accelerated Segment Test)

# FAST trick ⚡
# FAST smart shortcut use karta hai:
# 👉 sirf 16 pixels check karta hai circle me
# 👉 full calculation nahi karta

# Isliye:
# 🚀 super fast

import cv2

img = cv2.imread('Dog.jpg')  # Keep a color copy for marking corners
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # Convert to grayscale

# Create a FAST detector object
fast = cv2.FastFeatureDetector_create()

# Detect keypoints in the image
keypoints = fast.detect(gray, None)

# Draw keypoints on the original image
img_with_keypoints = cv2.drawKeypoints(
    img, 
    keypoints, 
    None, 
    color=(0, 255, 0), 
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

# Display the results
cv2.imshow('FAST Keypoints', img_with_keypoints)
cv2.waitKey(0)
cv2.destroyAllWindows()


# | Method     | Speed       | Accuracy |
# | ---------- | ----------- | -------- |
# | Harris     | Medium      | Good     |
# | Shi-Tomasi | Medium      | Better   |
# | FAST       | ⭐ Very Fast | Medium   |
