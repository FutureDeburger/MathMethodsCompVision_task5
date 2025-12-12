import cv2
import numpy as np


img = cv2.imread('10.jpeg')

# 1. Сегментация методом сдвига среднего
shifted = cv2.pyrMeanShiftFiltering(img, sp=20, sr=40, maxLevel=2)

# 2. Преобразуем в HSV для лучшей сегментации по цвету
hsv = cv2.cvtColor(shifted, cv2.COLOR_BGR2HSV)

# Создаем маску для двух сегментов
mask = np.zeros((img.shape[0] + 2, img.shape[1] + 2), dtype=np.uint8)

# 3. Применяем floodFill для первого сегмента (начинаем с центра)
h, w = img.shape[:2]
cv2.floodFill(shifted, mask, seedPoint=(w//4, h//2), newVal=(255, 0, 255),
              loDiff=(5, 5, 5), upDiff=(5, 5, 5), flags=8)

# 4. Применяем floodFill для второго сегмента (начинаем с другого места)
mask2 = np.zeros((img.shape[0] + 2, img.shape[1] + 2), dtype=np.uint8)
cv2.floodFill(shifted, mask2, seedPoint=(3*w//4, h//2), newVal=(0, 255, 255),
              loDiff=(5, 5, 5), upDiff=(5, 5, 5), flags=8)

# 5. Объединяем маски двух сегментов (где значение > 0)
combined_mask = np.zeros(img.shape[:2], dtype=np.uint8)
combined_mask[mask[1:-1, 1:-1] > 0] = 255
combined_mask[mask2[1:-1, 1:-1] > 0] = 255

# 6. Инвертируем маску (чтобы выделить всё КРОМЕ двух сегментов)
inverse_mask = cv2.bitwise_not(combined_mask)

# 7. Размываем изображение
blurred = cv2.GaussianBlur(img, (31, 31), 0)

# 8. Наложение: оригинал для сегментов, размытое для остального
result = img.copy()
result[inverse_mask == 255] = blurred[inverse_mask == 255]

cv2.imshow('Original', img)
cv2.imshow('Mean Shift Segmentation', shifted)
cv2.imshow('Combined Mask', combined_mask)
cv2.imshow('Inverse Mask', inverse_mask)
cv2.imshow('Result (blurred except 2 segments)', result)

cv2.waitKey(0)
cv2.destroyAllWindows()