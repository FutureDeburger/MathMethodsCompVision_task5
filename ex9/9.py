import cv2
import numpy as np


def remove_person_interactive(image_path):
    # Загружаем изображение
    img = cv2.imread(image_path)
    if img is None:
        print(f"Не удалось загрузить изображение: {image_path}")
        return

    img_copy = img.copy()

    mask = np.zeros(img.shape[:2], dtype=np.uint8)

    # Прямоугольник вокруг человека (пользователь должен выбрать)
    print("Выберите прямоугольник вокруг человека:")
    print("1. Нажмите и перетащите мышью для выделения прямоугольника")
    print("2. Нажмите 'g' для запуска сегментации")
    print("3. Нажмите 'r' для сброса выделения")
    print("4. Нажмите 's' для тонкой настройки маски")
    print("5. Нажмите 'f' для завершения и удаления человека")
    print("6. Нажмите ESC для выхода")

    rect = (0, 0, 1, 1)  # начальный прямоугольник
    drawing = False
    ix, iy = -1, -1
    temp_img = img.copy()

    def draw_rectangle(event, x, y, flags, param):
        nonlocal ix, iy, drawing, temp_img

        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            ix, iy = x, y
            temp_img = img.copy()

        elif event == cv2.EVENT_MOUSEMOVE:
            if drawing:
                temp_img = img.copy()
                cv2.rectangle(temp_img, (ix, iy), (x, y), (0, 255, 0), 2)

        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            cv2.rectangle(temp_img, (ix, iy), (x, y), (0, 255, 0), 2)

            # Сохраняем прямоугольник
            nonlocal rect
            x1, y1 = min(ix, x), min(iy, y)
            x2, y2 = max(ix, x), max(iy, y)
            rect = (x1, y1, x2 - x1, y2 - y1)

    cv2.namedWindow('Select Person')
    cv2.setMouseCallback('Select Person', draw_rectangle)

    # Модели для grabCut
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)

    while True:
        cv2.imshow('Select Person', temp_img)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('g'):  # Запуск сегментации grabCut
            if rect[2] > 1 and rect[3] > 1:  # Проверяем, что прямоугольник не нулевой
                # Инициализируем маску
                mask[:] = cv2.GC_PR_BGD  # вероятный фон
                mask[rect[1]:rect[1] + rect[3], rect[0]:rect[0] + rect[2]] = cv2.GC_PR_FGD  # вероятный передний план

                # Выполняем grabCut
                cv2.grabCut(img, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)

                # Создаем бинарную маску
                mask2 = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype('uint8')

                # Показываем результат сегментации
                segmented = cv2.bitwise_and(img, img, mask=mask2)
                cv2.imshow('Segmentation Result', segmented)

        elif key == ord('r'):  # Сброс
            temp_img = img.copy()
            mask[:] = 0
            rect = (0, 0, 1, 1)
            if 'Segmentation Result' in cv2.getWindowProperty('Segmentation Result', cv2.WND_PROP_VISIBLE):
                cv2.destroyWindow('Segmentation Result')

        elif key == ord('s'):  # Тонкая настройка маски
            print("Тонкая настройка маски:")
            print("- Нажмите 'b' и выделите мышью области фона")
            print("- Нажмите 'p' и выделите мышью области человека")
            print("- Нажмите 'g' для уточнения сегментации")
            print("- Нажмите ENTER для завершения настройки")

            temp_mask = mask.copy()
            brush_mode = 'background'  # 'background' или 'person'
            brush_size = 20

            def adjust_mask(event, x, y, flags, param):
                nonlocal temp_mask

                if event == cv2.EVENT_MOUSEMOVE and flags == cv2.EVENT_FLAG_LBUTTON:
                    if brush_mode == 'background':
                        # Закрашиваем как фон
                        cv2.circle(temp_mask, (x, y), brush_size, cv2.GC_BGD, -1)
                        cv2.circle(temp_img, (x, y), brush_size, (0, 0, 255), -1)
                    elif brush_mode == 'person':
                        # Закрашиваем как человека
                        cv2.circle(temp_mask, (x, y), brush_size, cv2.GC_FGD, -1)
                        cv2.circle(temp_img, (x, y), brush_size, (0, 255, 0), -1)

            cv2.setMouseCallback('Select Person', adjust_mask)

            while True:
                cv2.imshow('Select Person', temp_img)
                key2 = cv2.waitKey(1) & 0xFF

                if key2 == ord('b'):
                    brush_mode = 'background'
                    print("Режим: закраска фона (красный)")
                elif key2 == ord('p'):
                    brush_mode = 'person'
                    print("Режим: закраска человека (зеленый)")
                elif key2 == ord('g'):
                    # Обновляем сегментацию
                    cv2.grabCut(img, temp_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
                    mask[:] = temp_mask
                    mask2 = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype('uint8')
                    segmented = cv2.bitwise_and(img, img, mask=mask2)
                    cv2.imshow('Segmentation Result', segmented)
                elif key2 == 13:  # ENTER
                    mask[:] = temp_mask
                    cv2.setMouseCallback('Select Person', draw_rectangle)
                    break

        elif key == ord('f'):  # Удаление человека
            # Создаем окончательную маску человека
            person_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype('uint8')

            if np.sum(person_mask) > 0:  # Если есть что удалять
                # Удаляем человека с помощью inpainting
                result = cv2.inpaint(img, person_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

                # Показываем результат
                cv2.imshow('Person Removed', result)
                cv2.imwrite('person_removed.jpg', result)
                print("Результат сохранен в 'person_removed.jpg'")

                # Сохраняем маску
                cv2.imwrite('person_mask.jpg', person_mask)

            break

        elif key == 27:  # ESC
            break

    cv2.destroyAllWindows()


# Запуск функции
if __name__ == "__main__":
    remove_person_interactive('9.jpeg')