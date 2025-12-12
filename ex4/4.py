import cv2
import numpy as np


img = cv2.imread('4.jpeg', cv2.IMREAD_GRAYSCALE)

# Создаем небольшое нормальное распределение
filter_size = 15
gaussian_filter = np.zeros((filter_size, filter_size), dtype=np.float32)

center = filter_size // 2
sigma = 2.0
for i in range(filter_size):
    for j in range(filter_size):
        x = i - center
        y = j - center
        gaussian_filter[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
gaussian_filter /= np.sum(gaussian_filter)

# фильтр того же размера
rows, cols = img.shape
filter_padded = np.zeros((rows, cols), dtype=np.float32)

fy, fx = gaussian_filter.shape
start_y = (rows - fy) // 2
start_x = (cols - fx) // 2
filter_padded[start_y:start_y+fy, start_x:start_x+fx] = gaussian_filter

filter_padded = np.roll(filter_padded, -start_y, axis=0)
filter_padded = np.roll(filter_padded, -start_x, axis=1)

# ДПФ изображения и фильтра
img_float32 = np.float32(img)
dft_image = cv2.dft(img_float32, flags=cv2.DFT_COMPLEX_OUTPUT)
dft_filter = cv2.dft(filter_padded, flags=cv2.DFT_COMPLEX_OUTPUT)
dft_result = cv2.mulSpectrums(dft_image, dft_filter, 0)

# Обратное ДПФ
idft = cv2.idft(dft_result, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)

# Нормализация
idft_normalized = cv2.normalize(idft, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
img_show = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
filter_show = cv2.normalize(filter_padded, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

cv2.imshow('Original Image', img_show)
cv2.imshow('Padded Filter', filter_show)
cv2.imshow('Result after IDFT', idft_normalized)
cv2.waitKey(0)
cv2.destroyAllWindows()