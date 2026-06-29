# Canny Edge Detector ⭐⚡

# Pehle simple socho 👶

# Ab tak:

# Sobel → edges find karta tha
# Prewitt → edges find karta tha
# Laplacian → edges find karta tha

# Lekin problems:

# ❌ Noise bhi edge samajh leta hai
# ❌ Extra lines aa jati hain
# ❌ Weak edges miss ho sakti hain

# Canny in problems ko solve karta hai.

# Canny kya hai? 🤔
# Canny = ek smart edge detection algorithm
# Jo bolta hai:
# "Sirf important edges rakho" ✅
# Canny ka workflow 🧠

# Canny ke 5 steps hote hain:
# Image
#   |
#   ↓
# 1. Noise Removal
#   |
#   ↓
# 2. Gradient Find
#   |
#   ↓
# 3. Non-Maximum Suppression
#   |
#   ↓
# 4. Double Threshold
#   |
#   ↓
# 5. Edge Tracking
#   |
#   ↓
# Final Edges


import cv2

img = cv2.imread('Dog.jpg', 0)  # Read the image in grayscale

edges = cv2.Canny(img, 100, 200)  # Apply Canny edge detection

# Display the results
cv2.imshow('Original Image', img)
cv2.imshow('Canny Edge Detection', edges)
cv2.waitKey(0)
cv2.destroyAllWindows()


# Parameters:
# cv2.Canny(image, threshold1, threshold2)

# Example:

# 100, 200

# Matlab:

# 100 = weak threshold
# 200 = strong threshold