from PIL import Image

img = Image.open("Dog.jpg")

img.show()

img.save("newdog.jpg")