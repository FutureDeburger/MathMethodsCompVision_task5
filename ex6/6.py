import cv2
import numpy as np


def integral_45_degrees(image):
    h, w = image.shape
    size = h + w - 1
    integral_45 = np.zeros((size, size), dtype=np.float32)

    for y in range(h):
        for x in range(w):
            i = x + y
            j = x - y + h - 1
            integral_45[i, j] = image[y, x]

    for i in range(size):
        for j in range(size):
            if i > 0 and j > 0:
                integral_45[i, j] += integral_45[i - 1, j] + integral_45[i, j - 1] - integral_45[i - 1, j - 1]
            elif i > 0:
                integral_45[i, j] += integral_45[i - 1, j]
            elif j > 0:
                integral_45[i, j] += integral_45[i, j - 1]

    return integral_45


img = np.array([[1, 2, 3],
                       [4, 5, 6],
                       [7, 8, 9]], dtype=np.uint8)

integral_45 = integral_45_degrees(img)
print("Интегральное изображение, повернутое на 45 градусов:")
print(integral_45.astype(int))