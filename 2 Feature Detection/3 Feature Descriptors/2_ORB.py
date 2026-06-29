# ORB (Oriented FAST and Rotated BRIEF)
import cv2

img = cv2.imread('Dog.jpg')  # Keep a color copy for marking keypoints
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # Convert to grayscale

# Create an ORB detector object
orb = cv2.ORB_create()
keypoints, descriptors = orb.detectAndCompute(gray, None)

# Draw keypoints on the original image
img_with_keypoints = cv2.drawKeypoints(
    img,
    keypoints,
    None,
    color=(255, 0, 0),
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

# Display the results
cv2.imshow('ORB Keypoints', img_with_keypoints)
cv2.waitKey(0)
cv2.destroyAllWindows()