import cv2
import numpy as np

img = cv2.imread('bike.jpg')

# Конвертируем в оттенки серого и находим границы
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 50, 150)

# Поиск прямых
lines_p_img = img.copy()
lines_p = cv2.HoughLinesP(edges, 1, np.pi / 180, 50, minLineLength=30, maxLineGap=10)

if lines_p is not None:
    for line in lines_p:
        x1, y1, x2, y2 = line[0]
        cv2.line(lines_p_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

# Поиск окружностей
circles_img = img.copy()
gray_blurred = cv2.GaussianBlur(gray, (9, 9), 2)
circles = cv2.HoughCircles(gray_blurred, cv2.HOUGH_GRADIENT, 1.2, 50, param1=100, param2=30, minRadius=10, maxRadius=200)

if circles is not None:
    circles = np.uint16(np.around(circles))
    for circle in circles[0, :]:
        cv2.circle(circles_img, (circle[0], circle[1]), circle[2], (255, 0, 0), 3)


cv2.imshow('Original', img)
cv2.imshow('Edges', edges)
# cv2.imshow('Hough Lines', lines_img)
cv2.imshow('Hough Lines Progressive', lines_p_img)
cv2.imshow('Hough Circles', circles_img)

cv2.waitKey(0)
cv2.destroyAllWindows()