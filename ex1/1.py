import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('1.jpeg', cv2.IMREAD_GRAYSCALE)

# Задаем отношения порогов high:low
ratios = [(1.5, 1), (2.75, 1), (4, 1)]

subtasks = {
    'a': {'label': 'Верхний порог < 50', 'range': (10, 49), 'color': 'blue'},
    'b': {'label': 'Верхний порог 50-100', 'range': (50, 100), 'color': 'green'},
    'c': {'label': 'Верхний порог 100-150', 'range': (101, 150), 'color': 'orange'},
    'd': {'label': 'Верхний порог 150-200', 'range': (151, 200), 'color': 'red'},
    'e': {'label': 'Верхний порог 200-250', 'range': (201, 250), 'color': 'purple'}
}


for subtask_key, subtask_info in subtasks.items():

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'Пункт {subtask_key}: {subtask_info["label"]}', fontsize=16, fontweight='bold',
                 color=subtask_info['color'])

    axes[0, 0].imshow(image, cmap='gray')
    axes[0, 0].set_title('Исходное изображение', fontsize=12)
    axes[0, 0].axis('off')

    hist = cv2.calcHist([image], [0], None, [256], [0, 256])
    axes[0, 1].plot(hist, color='black')
    axes[0, 1].set_title('Гистограмма яркости', fontsize=12)
    axes[0, 1].set_xlabel('Яркость')
    axes[0, 1].set_ylabel('Частота')
    axes[0, 1].grid(True, alpha=0.3)

    axes[0, 2].axis('off')

    low_start, low_end = subtask_info['range']
    low_thresh = (low_start + low_end) // 2

    for j, (ratio_high, ratio_low) in enumerate(ratios):
        high_thresh = int(low_thresh * ratio_high)

        edges = cv2.Canny(image, low_thresh, high_thresh)

        ax = axes[1, j]
        ax.imshow(edges, cmap='gray')

        edge_pixels = np.sum(edges > 0)
        total_pixels = edges.size
        percentage = (edge_pixels / total_pixels) * 100

        ax.set_title(f'high:low = {ratio_high}:{ratio_low}\n'
                     f'high={high_thresh}, low={low_thresh}\n'
                     f'Границ: {edge_pixels} ({percentage:.1f}%)',
                     fontsize=11)
        ax.axis('off')

        for spine in ax.spines.values():
            spine.set_color(subtask_info['color'])
            spine.set_linewidth(3)

    plt.tight_layout()
    # plt.savefig(f'canny_{subtask_key}.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close(fig)

# ============== СВОДНАЯ ФИГУРА ДЛЯ СРАВНЕНИЯ ==============
# print("\n" + "=" * 80)
# print("СВОДНОЕ СРАВНЕНИЕ ВСЕХ ПОДПУНКТОВ")
# print("=" * 80)
#
# fig, axes = plt.subplots(len(subtasks), len(ratios) + 2, figsize=(20, 15))
# fig.suptitle('Сводное сравнение: детектор Кэнни с разными параметрами', fontsize=18, fontweight='bold')
#
# for i, (subtask_key, subtask_info) in enumerate(subtasks.items()):
#     low_start, low_end = subtask_info['range']
#     low_thresh = (low_start + low_end) // 2
#
#     # Столбец 1: Исходное изображение (только для первой строки)
#     if i == 0:
#         axes[i, 0].imshow(image, cmap='gray')
#         axes[i, 0].set_title('Исходное\nизображение', fontsize=12)
#     else:
#         axes[i, 0].axis('off')
#     axes[i, 0].axis('off')
#
#     # Столбец 2: Диапазон порогов и гистограмма с маркерами
#     ax = axes[i, 1]
#
#     # Гистограмма
#     hist = cv2.calcHist([image], [0], None, [256], [0, 256])
#     ax.plot(hist, color='gray', alpha=0.7)
#
#     # Маркеры порогов
#     ax.axvline(x=low_thresh, color=subtask_info['color'], linestyle='--',
#                linewidth=2, label=f'low={low_thresh}')
#
#     for ratio_high, _ in ratios:
#         high_thresh = int(low_thresh * ratio_high)
#         ax.axvline(x=high_thresh, color=subtask_info['color'],
#                    linestyle=':', linewidth=1, alpha=0.7)
#
#     ax.set_title(f'{subtask_key}: {subtask_info["label"]}\nlow={low_thresh}',
#                  fontsize=11, color=subtask_info['color'])
#     ax.set_xlabel('Яркость')
#     ax.set_ylabel('Частота')
#     ax.legend(loc='upper right', fontsize=9)
#     ax.grid(True, alpha=0.3)
#
#     # Столбцы 3-5: Результаты для трех отношений порогов
#     for j, (ratio_high, ratio_low) in enumerate(ratios):
#         high_thresh = int(low_thresh * ratio_high)
#         edges = cv2.Canny(image, low_thresh, high_thresh)
#
#         ax = axes[i, j + 2]
#         ax.imshow(edges, cmap='gray')
#
#         edge_pixels = np.sum(edges > 0)
#         total_pixels = edges.size
#         percentage = (edge_pixels / total_pixels) * 100
#
#         ax.set_title(f'high={high_thresh}\n({ratio_high}:{ratio_low})\n'
#                      f'{percentage:.1f}%', fontsize=10)
#         ax.axis('off')
#
# plt.tight_layout()
# plt.savefig('canny_summary.png', dpi=150, bbox_inches='tight')
# plt.show()
#
# # ============== ПОДПУНКТ f: АНАЛИЗ ==============
# print("\n" + "=" * 80)
# print("ПОДПУНКТ f: Анализ наблюдений и объяснение результатов")
# print("=" * 80)
#
# # Создаем таблицу результатов
# print("\nТаблица результатов:")
# print("-" * 90)
# print(f"{'Подпункт':<10} {'Диапазон':<20} {'low':<10} {'Отношение':<15} {'high':<10} {'Границ':<15} {'% от всего':<10}")
# print("-" * 90)
#
# results_table = []
#
# for subtask_key, subtask_info in subtasks.items():
#     low_start, low_end = subtask_info['range']
#     low_thresh = (low_start + low_end) // 2
#
#     row_results = []
#     for ratio_high, ratio_low in ratios:
#         high_thresh = int(low_thresh * ratio_high)
#         edges = cv2.Canny(image, low_thresh, high_thresh)
#         edge_count = np.sum(edges > 0)
#         percentage = (edge_count / edges.size) * 100
#
#         print(f"{subtask_key:<10} {subtask_info['label']:<20} "
#               f"{low_thresh:<10} {f'{ratio_high}:{ratio_low}':<15} "
#               f"{high_thresh:<10} {edge_count:<15} {percentage:<10.2f}")
#
#         row_results.append({
#             'high': high_thresh,
#             'edges': edge_count,
#             'percentage': percentage
#         })
#
#     results_table.append(row_results)
#
# print("-" * 90)
#
# # Анализ
# print("\nКлючевые наблюдения:")
# print("1. При низких порогах (пункт a): максимальное количество границ, много шума")
# print("2. При средних порогах (пункты b, c): оптимальный баланс детализации/шума")
# print("3. При высоких порогах (пункты d, e): только самые контрастные границы")
# print("4. Отношение 4:1 всегда дает меньше границ, чем 1.5:1 при тех же low")
# print("5. Эффект двойного порога: пиксели между порогами включаются только если")
# print("   соединены с пикселями выше верхнего порога")
#
# print("\nРекомендации по выбору параметров:")
# print("- Для анализа текстуры: low=20-40, high=30-100")
# print("- Для выделения контуров объектов: low=50-100, high=100-200")
# print("- Для поиска только сильных границ: low=100+, high=200+")
# print("- Отношение 2.75:1 - хороший компромисс для большинства задач")