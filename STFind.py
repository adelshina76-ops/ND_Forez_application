import xml.etree.ElementTree as ET
from tkinter import filedialog, Tk


def extract_filtered_int_values(point_nodes):
    """Извлечение int-значений из узлов Point, исключая единицы"""
    values = []

    for point_node in point_nodes:
        data_node = point_node.find('.//Data')
        if data_node is not None:
            int_nodes = data_node.findall('.//int')
            for int_node in int_nodes:
                val = float(int_node.text)
                if val != 1:  # Игнорируем единицы
                    values.append(val)

    return np.array(values)


def read_frf_file():
    """Открытие и чтение FRF файла"""
    # Создание окна выбора файла
    root = Tk()
    root.withdraw()  # Скрыть главное окно

    file_path = filedialog.askopenfilename(
        title='Выберите файл .frf',
        filetypes=[("FRF files", "*.frf"), ("All files", "*.*")]
    )

    if not file_path:
        print('Файл не был выбран.')
        return None, None, None, None

    # Парсинг XML
    tree = ET.parse(file_path)
    root_xml = tree.getroot()

    # Извлечение заголовка
    title_elem = root_xml.find('.//Title')
    raw_title = title_elem.text if title_elem is not None else 'Unknown'
    print(f'Название: {raw_title}')

    # Проверка типа файла
    type_elem = root_xml.find('.//Type')
    if type_elem is None:
        print('Тип файла не определен')
        return None, None, None, None

    type_value = type_elem.text
    print(f'Тип: {type_value}')

    # Обработка AllelicLadder (Стандарт длин)
    if type_value == 'AllelicLadder':
        size_standard_node = root_xml.find('.//Sizes')
        if size_standard_node is not None:
            sizes = []
            concentrations = []
            release_times = []

            size_elements = size_standard_node.findall('.//double')
            for size_elem in size_elements:
                sizes.append(float(size_elem.text))
                concentrations.append(float(size_elem.get('Concentration', 0)))

                release_time_str = size_elem.get('ReleaseTime', '0:0:0')
                time_parts = [int(x) for x in release_time_str.split(':')]
                release_times.append(time_parts[0] * 3600 + time_parts[1] * 60 + time_parts[2])

            sizes = np.array(sizes)
            concentrations = np.array(concentrations)
            release_times = np.array(release_times)

            # Извлечение data из Point узлов
            point_nodes = root_xml.findall('.//Point')
            data = extract_filtered_int_values(point_nodes)

            print(f'\nИзвлечено данных:')
            print(f'  - Размеры (sizes): {len(sizes)} элементов')
            print(f'  - Концентрации (concentrations): {len(concentrations)} элементов')
            print(f'  - Данные сигнала (data): {len(data)} точек')

            return data, sizes, concentrations, raw_title
    else:
        print(f'Неизвестный тип файла: {type_value}')
        return None, None, None, None


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, peak_widths, peak_prominences
from scipy.ndimage import gaussian_filter1d


def plot_data(data, sizes=None, concentrations=None, title='График данных'):
    """Построение графика данных с анализом пиков"""
    if data is None or len(data) == 0:
        print('Нет данных для построения графика')
        return

    # ========== ПРЕДВАРИТЕЛЬНАЯ ФИЛЬТРАЦИЯ ДАННЫХ ==========
    print('\nШаг 1: Сглаживание сигнала (Гауссовский фильтр)')
    sigma = 2.0  # Параметр сглаживания (можно регулировать: 1-3)
    data_smoothed = gaussian_filter1d(data, sigma=sigma)

    print(f'  Параметр сглаживания (sigma): {sigma}')
    print(f'  ✓ Применен Гауссовский фильтр')

    # 2. Удаление базовой линии (baseline correction)
    print('\nШаг 2: Коррекция базовой линии')

    # Простой метод: вычитаем минимальное значение или процентиль
    baseline = np.percentile(data_smoothed, 5)  # 5-й процентиль как базовая линия
    data_baseline_corrected = data_smoothed - baseline
    data_baseline_corrected[data_baseline_corrected < 0] = 0  # Убираем отрицательные значения

    print(f'  Базовая линия (5-й процентиль): {baseline:.2f}')
    print(f'  ✓ Базовая линия вычтена')

    # Итоговые отфильтрованные данные
    data = data_baseline_corrected

    # Поиск всех пиков
    height_threshold = 0.05 * np.max(data)
    distance = max(5, len(data) // 200)

    peaks, properties = find_peaks(data,
                                   height=height_threshold,
                                   distance=distance,
                                   prominence=0.01 * np.max(data),
                                   width=1)

    print(f'\n{"=" * 80}')
    print(f'НАЙДЕНО ПИКОВ: {len(peaks)}')
    print(f'{"=" * 80}\n')

    if len(peaks) == 0:
        print('Пики не найдены. Попробуйте изменить параметры поиска.')
        fig, ax = plt.subplots(figsize=(14, 7))
        x = np.arange(len(data))
        ax.plot(x, data, linewidth=2, color='blue', label='Сигнал')
        ax.set_xlabel('Номер точки', fontsize=12)
        ax.set_ylabel('Интенсивность', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.show()
        return

    # Расчет дополнительных характеристик пиков
    prominences, left_bases, right_bases = peak_prominences(data, peaks)
    widths, width_heights, left_ips, right_ips = peak_widths(data, peaks, rel_height=0.5)

    # Расчет площадей под пиками
    areas = []
    for i in range(len(peaks)):
        left_idx = int(left_ips[i])
        right_idx = int(right_ips[i])
        area = np.trapezoid(data[left_idx:right_idx])
        areas.append(area)
    areas = np.array(areas)

    # ========== БАЛЛЬНАЯ СИСТЕМА ОЦЕНКИ ПИКОВ ==========
    print(f'\n{"=" * 80}')
    print('БАЛЛЬНАЯ ОЦЕНКА ПИКОВ')
    print(f'{"=" * 80}\n')

    n_peaks = len(peaks)
    n_sizes = len(sizes) if sizes is not None else 11

    # Создаем DataFrame для отслеживания баллов на каждом этапе
    scoring_data = []
    for i in range(n_peaks):
        scoring_data.append({
            'Пик №': i + 1,
            'Позиция': peaks[i],
            'Высота': data[peaks[i]],
            'Ширина FWHM': widths[i],
            'Площадь': areas[i],
            'Проминенс': prominences[i],
            'Баллы_начало': 0.0
        })

    df_scoring = pd.DataFrame(scoring_data)
    Points = np.zeros(n_peaks)  # Массив баллов для каждого пика

    # === ЭТАП 1. Отбор по площади ===
    print('ЭТАП 1: Отбор по площади пиков')

    stage1_points = np.zeros(n_peaks)

    # Всем пикам с площадью > 1 добавляем +1 балл
    print('  Пики с площадью > 1:')
    for i in range(n_peaks):
        if areas[i] > 1:
            stage1_points[i] += 1
            Points[i] += 1
            print(f'  Пик #{i + 1}: площадь = {areas[i]:.2f} > 1 → +1 балл')

    df_scoring['Этап1_добавлено'] = stage1_points
    df_scoring['Этап1_всего'] = Points.copy()

    # === ЭТАП 2. Оценка ширины на полувысоте (FWHM) ===
    print('\nЭТАП 2: Оценка ширины на полувысоте (FWHM)')
    sorted_widths_indices = np.argsort(widths)[::-1]

    stage2_points = np.zeros(n_peaks)

    if n_peaks > 1:
        # Находим индекс пика с максимальной шириной
        max_width_idx = sorted_widths_indices[0]

        # Максимальному пику даем 0 баллов
        stage2_points[max_width_idx] = 0.0
        Points[max_width_idx] += 0.0
        print(f'  Пик #{max_width_idx + 1}: FWHM = {widths[max_width_idx]:.2f} (максимум) → +0.000 балл')

        # Для остальных пиков нормализуем от 0 до 0.95
        if n_peaks > 1:
            remaining_indices = sorted_widths_indices[1:]  # Все кроме максимального
            remaining_widths = widths[remaining_indices]

            width_range = np.max(remaining_widths) - np.min(remaining_widths)
            if width_range > 0:
                # Нормализуем остальные от 0 до 0.95
                norm_widths_remaining = ((remaining_widths - np.min(remaining_widths)) / width_range) * 0.95

                for i, idx in enumerate(remaining_indices):
                    stage2_points[idx] = norm_widths_remaining[i]
                    Points[idx] += norm_widths_remaining[i]
                    print(f'  Пик #{idx + 1}: FWHM = {widths[idx]:.2f}, норм. балл = {norm_widths_remaining[i]:.3f}')
            else:
                # Если все остальные одинаковые, даем им средний балл
                for idx in remaining_indices:
                    stage2_points[idx] = 0.475
                    Points[idx] += 0.475
                    print(f'  Пик #{idx + 1}: FWHM = {widths[idx]:.2f}, норм. балл = 0.475')
    else:
        # Если пик всего один
        stage2_points[0] = 0.0
        Points[0] += 0.0
        print(f'  Пик #1: FWHM = {widths[0]:.2f} (единственный) → +0.000 балл')

    df_scoring['Этап2_добавлено'] = stage2_points
    df_scoring['Этап2_всего'] = Points.copy()

    # === ЭТАП 3. Соотношение высота/ширина ===
    print('\nЭТАП 3: Соотношение высота/ширина')
    R = data[peaks] / widths
    sorted_R_indices = np.argsort(R)[::-1]

    stage3_points = np.zeros(n_peaks)

    if n_peaks > 1:
        # Находим индекс пика с максимальным соотношением H/W
        max_R_idx = sorted_R_indices[0]

        # Даем максимальному пику +1 балл
        stage3_points[max_R_idx] = 1.0
        Points[max_R_idx] += 1.0
        print(f'  Пик #{max_R_idx + 1}: H/W = {R[max_R_idx]:.2f} (максимум) → +1.000 балл')

        # Для остальных пиков нормализуем от 0 до 0.95
        if n_peaks > 1:
            remaining_indices = sorted_R_indices[1:]  # Все кроме максимального
            remaining_R = R[remaining_indices]

            R_range = np.max(remaining_R) - np.min(remaining_R)
            if R_range > 0:
                # Нормализуем остальные от 0 до 0.95
                norm_R_remaining = ((remaining_R - np.min(remaining_R)) / R_range) * 0.95

                for i, idx in enumerate(remaining_indices):
                    stage3_points[idx] = norm_R_remaining[i]
                    Points[idx] += norm_R_remaining[i]
                    print(f'  Пик #{idx + 1}: H/W = {R[idx]:.2f}, норм. балл = {norm_R_remaining[i]:.3f}')
            else:
                # Если все остальные одинаковые, даем им средний балл
                for idx in remaining_indices:
                    stage3_points[idx] = 0.475
                    Points[idx] += 0.475
                    print(f'  Пик #{idx + 1}: H/W = {R[idx]:.2f}, норм. балл = 0.475')
    else:
        # Если пик всего один
        stage3_points[0] = 1.0
        Points[0] += 1.0
        print(f'  Пик #1: H/W = {R[0]:.2f} (единственный) → +1.000 балл')

    df_scoring['Этап3_добавлено'] = stage3_points
    df_scoring['Этап3_всего'] = Points.copy()

    # === ЭТАП 4. Оценка проминенса (от 1 до 0) ===
    print('\nЭТАП 4: Оценка проминенса')
    sorted_prom_indices = np.argsort(prominences)[::-1]

    stage4_points = np.zeros(n_peaks)

    if n_peaks > 1:
        # Находим индекс пика с максимальным проминенсом
        max_prom_idx = sorted_prom_indices[0]

        # Даем максимальному пику +1 балл
        stage4_points[max_prom_idx] = 1.0
        Points[max_prom_idx] += 1.0
        print(f'  Пик #{max_prom_idx + 1}: проминенс = {prominences[max_prom_idx]:.2f} (максимум) → +1.000 балл')

        # Для остальных пиков нормализуем от 0 до 0.95
        if n_peaks > 1:
            remaining_indices = sorted_prom_indices[1:]  # Все кроме максимального
            remaining_prom = prominences[remaining_indices]

            prom_range = np.max(remaining_prom) - np.min(remaining_prom)
            if prom_range > 0:
                # Нормализуем остальные от 0 до 0.95
                norm_prom_remaining = ((remaining_prom - np.min(remaining_prom)) / prom_range) * 0.95

                for i, idx in enumerate(remaining_indices):
                    stage4_points[idx] = norm_prom_remaining[i]
                    Points[idx] += norm_prom_remaining[i]
                    print(
                        f'  Пик #{idx + 1}: проминенс = {prominences[idx]:.2f}, норм. балл = {norm_prom_remaining[i]:.3f}')
            else:
                # Если все остальные одинаковые, даем им средний балл
                for idx in remaining_indices:
                    stage4_points[idx] = 0.475
                    Points[idx] += 0.475
                    print(f'  Пик #{idx + 1}: проминенс = {prominences[idx]:.2f}, норм. балл = 0.475')
    else:
        # Если пик всего один
        stage4_points[0] = 1.0
        Points[0] += 1.0
        print(f'  Пик #1: проминенс = {prominences[0]:.2f} (единственный) → +1.000 балл')

    df_scoring['Этап4_добавлено'] = stage4_points
    df_scoring['Этап4_всего'] = Points.copy()

    # === ВЫВОД ТАБЛИЦЫ БАЛЛОВ ПО ЭТАПАМ ===
    print(f'\n{"=" * 120}')
    print('ТАБЛИЦА БАЛЛОВ ПО ЭТАПАМ (от первого пика к последнему):')
    print('=' * 120)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 150)
    pd.set_option('display.float_format', '{:.3f}'.format)
    print(df_scoring.to_string(index=False))
    print('=' * 120)

    # === ИТОГОВАЯ СОРТИРОВКА ПО БАЛЛАМ ===
    print(f'\n{"=" * 80}')
    print('ИТОГОВАЯ ОЦЕНКА ПИКОВ')
    print(f'{"=" * 80}\n')

    # Сортируем пики по баллам (по убыванию)
    sorted_indices = np.argsort(Points)[::-1]

    # Выбираем топ-N (по количеству sizes)
    n_selected = min(n_sizes, n_peaks)
    selected_peaks_indices = sorted_indices[:n_selected]

    print(f'Выбрано топ-{n_selected} пиков по баллам (до сортировки по позиции):\n')
    for rank, idx in enumerate(selected_peaks_indices):
        print(f'  Ранг {rank + 1}: Пик #{idx + 1} (поз. {peaks[idx]}) - {Points[idx]:.2f} баллов')

    # ВАЖНО: Сортируем выбранные пики по их позиции в массиве data (по возрастанию индекса)
    selected_peaks_indices_sorted = np.sort(selected_peaks_indices)

    print(f'\n{"=" * 80}')
    print(f'ПИКИ ПОСЛЕ СОРТИРОВКИ ПО ПОЗИЦИИ (для присвоения размеров):')
    print('=' * 80)

    # Присваиваем размеры выбранным пикам в порядке их появления в массиве
    selected_peaks_with_sizes = []
    for i, idx in enumerate(selected_peaks_indices_sorted):
        size_value = sizes[i] if sizes is not None and i < len(sizes) else None
        selected_peaks_with_sizes.append({
            'Порядок': i + 1,
            'Пик №': idx + 1,
            'Позиция': peaks[idx],
            'Баллы': Points[idx],
            'Высота': data[peaks[idx]],
            'Ширина': widths[idx],
            'Площадь': areas[i],
            'Проминенс': prominences[idx],
            'Размер, пн': size_value
        })
        print(f'  {i + 1}. Пик #{idx + 1} (поз. {peaks[idx]}) - {Points[idx]:.2f} баллов → размер: {size_value} пн')

    df_selected = pd.DataFrame(selected_peaks_with_sizes)

    # === ТАБЛИЦА ВСЕХ ХАРАКТЕРИСТИК ПИКОВ ===
    print(f'\n{"=" * 120}')
    print('ПОЛНАЯ ТАБЛИЦА ХАРАКТЕРИСТИК ВСЕХ ПИКОВ:')
    print('=' * 120)

    full_table_data = []
    for i in range(n_peaks):
        full_table_data.append({
            'Пик №': i + 1,
            'Позиция': peaks[i],
            'Высота': data[peaks[i]],
            'Ширина FWHM': widths[i],
            'Площадь': areas[i],
            'Проминенс': prominences[i],
            'Лев.граница': int(left_ips[i]),
            'Прав.граница': int(right_ips[i]),
            'Баллы': Points[i],
            'Выбран': '✓' if i in selected_peaks_indices_sorted else ''
        })

    df_full = pd.DataFrame(full_table_data)
    pd.set_option('display.float_format', '{:.2f}'.format)
    print(df_full.to_string(index=False))
    print('=' * 120)

    # ========== ПОСТРОЕНИЕ ГРАФИКОВ ==========
    fig = plt.figure(figsize=(16, 12))

    # График 1: Все пики с баллами
    ax1 = plt.subplot(3, 1, 1)
    x = np.arange(len(data))
    ax1.plot(x, data, linewidth=2, color='blue', label='Сигнал', alpha=0.7)

    # Все пики (серые)
    ax1.plot(peaks, data[peaks], 'o', color='gray', markersize=6,
             label=f'Все пики ({n_peaks})', alpha=0.5, zorder=3)

    # Выбранные пики (красные, крупнее)
    selected_peaks_pos = peaks[selected_peaks_indices_sorted]
    ax1.plot(selected_peaks_pos, data[selected_peaks_pos], 'ro',
             markersize=10, label=f'Выбранные пики ({n_selected})', zorder=5)

    # Подписи с баллами для всех пиков
    for i in range(n_peaks):
        color = 'red' if i in selected_peaks_indices_sorted else 'gray'
        fontweight = 'bold' if i in selected_peaks_indices_sorted else 'normal'
        fontsize = 9 if i in selected_peaks_indices_sorted else 7

        ax1.text(peaks[i], data[peaks[i]] * 1.02, f'{Points[i]:.1f}',
                 verticalalignment='bottom',
                 horizontalalignment='center',
                 fontsize=fontsize, fontweight=fontweight,
                 color=color,
                 bbox=dict(boxstyle='round,pad=0.2',
                           facecolor='yellow' if i in selected_peaks_indices_sorted else 'lightgray',
                           alpha=0.7))

    ax1.set_xlabel('Номер точки (позиция)', fontsize=12)
    ax1.set_ylabel('Интенсивность', fontsize=12)
    ax1.set_title(f'{title} - Балльная оценка (красные = топ-{n_selected})',
                  fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right')
    ax1.set_xlim(0, len(data))
    ax1.set_ylim(0, np.max(data) * 1.15)

    # График 2: Выбранные пики с присвоенными размерами
    ax2 = plt.subplot(3, 1, 2)
    ax2.plot(x, data, linewidth=2, color='blue', label='Сигнал', alpha=0.7)

    # Выбранные пики
    ax2.plot(selected_peaks_pos, data[selected_peaks_pos], 'ro',
             markersize=10, label=f'Выбранные пики', zorder=5)

    # Подписи с размерами (теперь размеры присваиваются по порядку позиций)
    for i, idx in enumerate(selected_peaks_indices_sorted):
        peak_pos = peaks[idx]
        size_value = sizes[i] if sizes is not None and i < len(sizes) else '?'

        ax2.text(peak_pos, data[peak_pos] * 1.02,
                 f'{size_value} пн',
                 verticalalignment='bottom',
                 horizontalalignment='center',
                 fontsize=10, fontweight='bold',
                 color='darkgreen',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.8))

    # Ширина на полувысоте для выбранных пиков
    for idx in selected_peaks_indices_sorted:
        ax2.hlines(width_heights[idx], left_ips[idx], right_ips[idx],
                   color='red', linestyle='--', linewidth=1.5, alpha=0.6)

    # Устанавливаем метки оси X по выбранным пикам
    if sizes is not None:
        ax2.set_xticks(selected_peaks_pos)
        size_labels = []
        for i in range(len(selected_peaks_indices_sorted)):
            size_labels.append(f'{int(sizes[i])}' if i < len(sizes) else '?')
        ax2.set_xticklabels(size_labels, rotation=45, ha='right')

    ax2.set_xlabel('Длина фрагментов, пн', fontsize=12)
    ax2.set_ylabel('Интенсивность', fontsize=12)
    ax2.set_title(f'Выбранные топ-{n_selected} пиков с присвоенными размерами (отсортированы по позиции)',
                  fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper right')
    ax2.set_xlim(0, len(data))
    ax2.set_ylim(0, np.max(data) * 1.15)

    # График 3: ПОЛНЫЙ график со ВСЕМИ пронумерованными пиками
    ax3 = plt.subplot(3, 1, 3)

    # Весь сигнал
    x_full = np.arange(len(data))
    ax3.plot(x_full, data, linewidth=2, color='blue', alpha=0.7, label='Сигнал')

    # Все пики
    ax3.plot(peaks, data[peaks], 'o', color='gray', markersize=8,
             alpha=0.6, zorder=3, label=f'Все пики ({n_peaks})')

    # Выбранные пики выделяем красным
    ax3.plot(selected_peaks_pos, data[selected_peaks_pos], 'ro',
             markersize=10, zorder=5, label=f'Выбранные ({n_selected})')

    # Нумеруем ВСЕ пики
    for i in range(n_peaks):
        peak_pos = peaks[i]
        is_selected = i in selected_peaks_indices_sorted

        # Цвет и стиль для выбранных и невыбранных
        color = 'red' if is_selected else 'blue'
        fontweight = 'bold' if is_selected else 'normal'
        fontsize = 9 if is_selected else 7
        facecolor = 'yellow' if is_selected else 'lightblue'

        # Подпись: Номер пика и его индекс в массиве data
        ax3.text(peak_pos, data[peak_pos] * 1.03,
                 f'#{i + 1}\n[{peak_pos}]',
                 verticalalignment='bottom',
                 horizontalalignment='center',
                 fontsize=fontsize,
                 fontweight=fontweight,
                 color=color,
                 bbox=dict(boxstyle='round,pad=0.3',
                           facecolor=facecolor,
                           alpha=0.7,
                           edgecolor=color))

    ax3.set_xlabel('Индекс в массиве data', fontsize=12)
    ax3.set_ylabel('Интенсивность', fontsize=12)
    ax3.set_title('Полный обзор: все пики пронумерованы (формат: #номер_пика\\n[индекс_в_data])',
                  fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc='upper right')
    ax3.set_xlim(0, len(data))
    ax3.set_ylim(0, np.max(data) * 1.15)

    plt.tight_layout()
    plt.show()


def main():
    """Главная функция"""
    print('=== Анализ FRF файла ===\n')

    # Чтение файла
    data, sizes, concentrations, title = read_frf_file()

    if data is not None:
        print(f'\n{"=" * 50}')
        print('СТАТИСТИКА ДАННЫХ:')
        print(f'{"=" * 50}')
        print(f'Минимум: {np.min(data):.2f}')
        print(f'Максимум: {np.max(data):.2f}')
        print(f'Среднее: {np.mean(data):.2f}')
        print(f'{"=" * 50}\n')

        if sizes is not None:
            print('РАЗМЕРЫ ФРАГМЕНТОВ:')
            print(sizes)
            print(f'\nКОНЦЕНТРАЦИИ:')
            print(concentrations)
            print(f'{"=" * 50}\n')

        # Построение графика
        plot_data(data, sizes, concentrations, title=title)
    else:
        print('Не удалось извлечь данные из файла.')


if __name__ == '__main__':
    main()
