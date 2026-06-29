# BRIEF Binary Robust Independent Elementary Features
import cv2

img = cv2.imread('Dog.jpg')  # Keep a color copy for marking keypoints
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # Convert to grayscale

# Create a BRIEF extractor object
brief = cv2.xfeatures2d.BriefDescriptorExtractor_create()

# Detect keypoints in the image using FAST
fast = cv2.FastFeatureDetector_create()
keypoints = fast.detect(gray, None)

# Compute BRIEF descriptors for the detected keypoints
_, descriptors = brief.compute(gray, keypoints)

# Draw keypoints on the original image
img_with_keypoints = cv2.drawKeypoints(
    img,
    keypoints,
    None,
    color=(255, 0, 0),
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

# Display the results
cv2.imshow('BRIEF Keypoints', img_with_keypoints)
cv2.waitKey(0)
cv2.destroyAllWindows()
