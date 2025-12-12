import cv2
import numpy as np


img = cv2.imread('5.jpeg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Вычисляем интегральное изображение
integral = cv2.integral(gray)

img_horizontal = img.copy()
img_vertical = img.copy()

height, width = gray.shape

# Поиск горизонтальных линий
for y in range(20, height - 20, 10):  # Проверяем каждые 10 пикселей по вертикали
    for x in range(20, width - 100, 5):  # Сдвигаемся по горизонтали
        # Прямоугольник для горизонтальной линии: высокий и узкий
        rect_height = 5
        rect_width = 80

        # Вычисляем сумму интенсивностей в прямоугольнике
        x1, y1 = x, y
        x2, y2 = x + rect_width, y + rect_height

        # Используем интегральное изображение
        sum_rect = (integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1])

        # Средняя интенсивность в прямоугольнике
        avg_intensity = sum_rect / (rect_width * rect_height)

        # Порог для обнаружения линии (темная или светлая)
        if avg_intensity < 100 or avg_intensity > 180:
            cv2.rectangle(img_horizontal, (x1, y1), (x2, y2), (0, 255, 0), 1)

# Поиск вертикальных линий
for x in range(20, width - 20, 10):
    for y in range(20, height - 100, 5):

        rect_width = 5
        rect_height = 80

        x1, y1 = x, y
        x2, y2 = x + rect_width, y + rect_height

        sum_rect = (integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1])
        avg_intensity = sum_rect / (rect_width * rect_height)

        if avg_intensity < 100 or avg_intensity > 180:
            cv2.rectangle(img_vertical, (x1, y1), (x2, y2), (0, 0, 255), 1)


cv2.imshow('Original Image', img)
# cv2.imshow('Gray Image', gray)

integral_display = cv2.normalize(integral[1:, 1:], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
integral_display_small = integral_display[:100, :100]
cv2.imshow('Integral Image (first 100x100)', integral_display_small)
cv2.imshow('Horizontal Lines Detection', img_horizontal)
cv2.imshow('Vertical Lines Detection', img_vertical)
cv2.waitKey(0)
cv2.destroyAllWindows()