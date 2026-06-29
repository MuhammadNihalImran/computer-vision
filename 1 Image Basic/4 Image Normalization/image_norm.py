# ### 👶 Image Normalization (Super Simple)

# Image ke pixels 0 se 255 tak hote hain.

# AI ke liye ye values thodi badi hoti hain 😵

# Isliye hum unko chhota kar dete hain.

# ---

# ### 📌 Normalization kya hai?

# Pixels ko **0 se 1** ke beech lana.

# ---

# ### 🧠 Formula:

# ```python
# normalized = pixel / 255
# ```

# ---

# ### 📊 Example:

# * 255 → 1.0
# * 128 → 0.5
# * 0 → 0.0

# ---

# ### ⭐ Kyun use karte hain?

# ✔ AI jaldi seekhta hai
# ✔ Training stable hoti hai
# ✔ Accuracy better hoti hai


import cv2

img = cv2.imread("Dog_copy.jpg")

norm_img = img / 255.0

print(norm_img[0][0])  # Normalized pixel value