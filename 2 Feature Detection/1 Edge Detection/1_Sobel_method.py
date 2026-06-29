# Parameters samjho 👇
# cv2.Sobel(img, depth, dx, dy, ksize)

# dx = 1, dy = 0
# X direction
# ➡️ vertical edges

# dx = 0, dy = 1
# Y direction
# ⬆️ horizontal edges

# ksize = 3
# Filter size

# Simple example 👶
# Imagine pencil se drawing:

# Sobel:
# "Jahan pencil ki line change ho rahi hai, wahan mark laga do"

# Sobel ke pros:
# ✅ Simple
# ✅ Fast
# ✅ Noise thoda handle karta hai

# Cons:
# ❌ Perfect nahi
# ❌ Kabhi extra edges detect karta hai





import cv2

img = cv2.imread('Dog.jpg', 0)  # Read the image in grayscale

# Apply Sobel operator in the x direction
sobel_x = cv2.Sobel(img,cv2.CV_64F,1,0,ksize=3)

# Apply Sobel operator in the y direction
sobel_y = cv2.Sobel(img,cv2.CV_64F,0,1,ksize=3)

# Combine the gradients
sobel_combined = cv2.magnitude(sobel_x, sobel_y)

# Convert the result to uint8
sobel_combined = cv2.convertScaleAbs(sobel_combined)

# Display the results
cv2.imshow('Original Image', img)
cv2.imshow('Sobel X', sobel_x)
cv2.imshow('Sobel Y', sobel_y)
cv2.imshow('Sobel Combined', sobel_combined)
cv2.waitKey(0)
cv2.destroyAllWindows()