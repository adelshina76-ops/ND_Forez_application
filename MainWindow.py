import xml.etree.ElementTree as ET
import numpy as np
from scipy.signal import find_peaks, savgol_filter
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from datetime import datetime
import os
from matplotlib.figure import Figure
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, PageBreak, Image as RLImage, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
import io
import warnings


class FRFAnalyzer:
    def __init__(self):
        self.SizeStandard_data = []
        self.GenLib_data = []
        self.Sizes = []
        self.Concentrations = []
        self.ReleaseTimes = []
        self.SizeStandard_titles = []
        self.GenLib_titles = []
        self.found_allelic_ladder = False
        self.found_genlib = False
        self.results = []

    def analyze_frf_files(self):
        """Главная функция запуска программы"""
        filenames = filedialog.askopenfilenames(
            title='Выберите файлы .frf',
            filetypes=[("FRF files", "*.frf"), ("All files", "*.*")]
        )

        if not filenames:
            print('Файлы не были выбраны.')
            return

        for file_path in filenames:
            try:
                self.process_file(file_path)
            except Exception as e:
                print(f'Ошибка при обработке файла {os.path.basename(file_path)}: {str(e)}')

        if not self.found_allelic_ladder:
            messagebox.showwarning('Внимание', 'Стандарт длин не был найден!')

        if not self.found_genlib:
            messagebox.showwarning('Внимание', 'Геномная библиотека не была найдена!')

        if self.found_allelic_ladder or self.found_genlib:
            self.create_gui()

    def process_file(self, file_path):
        """Чтение и парсинг XML-файла"""
        tree = ET.parse(file_path)
        root = tree.getroot()

        title_elem = root.find('.//Title')
        raw_title = title_elem.text if title_elem is not None else 'Unknown'

        type_elem = root.find('.//Type')
        if type_elem is not None:
            type_value = type_elem.text

            if type_value == 'AllelicLadder':
                self.process_allelic_ladder(root, raw_title)
            elif type_value == 'Sample':
                self.process_sample(root, raw_title)

    def process_allelic_ladder(self, root, raw_title):
        """Обработка AllelicLadder (SizeStandard)"""
        size_standard_node = root.find('.//Sizes')
        if size_standard_node is not None:
            self.found_allelic_ladder = True
            self.SizeStandard_titles.append(raw_title)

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

            self.Sizes.append(np.array(sizes))
            self.Concentrations.append(np.array(concentrations))
            self.ReleaseTimes.append(np.array(release_times))

            point_nodes = root.findall('.//Point')
            self.SizeStandard_data.append(self.extract_filtered_int_values(point_nodes))

    def process_sample(self, root, raw_title):
        """Обработка Sample (GenLib)"""
        self.found_genlib = True
        self.GenLib_titles.append(f'GenLib_{raw_title}')

        point_nodes = root.findall('.//Point')
        self.GenLib_data.append(self.extract_filtered_int_values(point_nodes))

    def extract_filtered_int_values(self, point_nodes):
        """Извлечение int-значений, исключая единицы"""
        values = []

        for point_node in point_nodes:
            data_node = point_node.find('.//Data')
            if data_node is not None:
                int_nodes = data_node.findall('.//int')
                for int_node in int_nodes:
                    val = float(int_node.text)
                    if val != 1:
                        values.append(val)

        return np.array(values)

    def SDFind1_2(self, data, sizes, release_times, concentrations):
        """
        Функция для поиска пиков в стандарте длин
        Возвращает: peak_locations, led_area, normalized_data, SD_molarity
        """
        # Нормализация данных
        ZrRef = data / np.max(data) if np.max(data) > 0 else data

        # Поиск пиков
        height_threshold = 0.05 * np.max(ZrRef)
        distance = max(10, len(ZrRef) // 100)

        peaks, properties = find_peaks(ZrRef, height=height_threshold, distance=distance)

        # Сортировка пиков по высоте и выбор наиболее значимых
        if len(peaks) > len(sizes):
            peak_heights = ZrRef[peaks]
            sorted_indices = np.argsort(peak_heights)[::-1]
            peaks = peaks[sorted_indices[:len(sizes)]]
            peaks = np.sort(peaks)

        # Расчет площадей под пиками
        led_area = []
        for peak in peaks:
            # Определение границ пика
            left = max(0, peak - 20)
            right = min(len(ZrRef), peak + 20)
            area = np.trapz(ZrRef[left:right])
            led_area.append(area * 1e7)  # Масштабирование для отображения

        led_area = np.array(led_area)

        # Расчет молярности для стандарта длин
        # Молярность (нмоль/л) = Концентрация (нг/мкл) / (Длина * 650 Да/пн) * 10^6
        MW_bp = 650  # Средняя молекулярная масса одной пары оснований
        SD_molarity = (concentrations / (sizes * MW_bp)) * 1e6  # нмоль/л

        return peaks, led_area, ZrRef, SD_molarity

    def GLFind_2_3(self, genlib_data, peak_locations, sizes, concentrations):
        """
        Функция для анализа геномной библиотеки
        """
        # Денойзинг данных с помощью Savitzky-Golay фильтра
        window_length = min(51, len(genlib_data) if len(genlib_data) % 2 == 1 else len(genlib_data) - 1)
        if window_length < 5:
            window_length = 5

        denoised_data = savgol_filter(genlib_data, window_length, 3)

        # Создание калибровочной кривой (полином 4-й степени)
        p = np.polyfit(sizes, peak_locations, 4)

        # Функция для преобразования позиции в длину фрагмента
        def position_to_length(pos):
            # Обратное преобразование
            roots = np.roots([p[0], p[1], p[2], p[3], p[4] - pos])
            real_roots = roots[np.isreal(roots)].real
            valid_roots = real_roots[(real_roots >= sizes.min()) & (real_roots <= sizes.max())]
            return valid_roots[0] if len(valid_roots) > 0 else np.interp(pos, peak_locations, sizes)

        # Создание массива соответствия позиций и длин
        t_main = np.arange(len(denoised_data))
        mainCorr = np.array([position_to_length(i) for i in t_main])

        # Поиск пиков в геномной библиотеке
        height_threshold = 0.03 * np.max(denoised_data)
        distance = max(5, len(denoised_data) // 200)

        lib_peaks, _ = find_peaks(denoised_data, height=height_threshold, distance=distance)

        if len(lib_peaks) == 0:
            return self._empty_gl_result()

        # Классификация пиков
        st_peaks = []  # Пики стандарта (st_peaks - совпадают с калибровочными)
        st_length = []
        library_peaks = []  # Пики библиотеки
        LibPeakLocations = []
        unrecognized_peaks = []

        tolerance = 10  # Допуск для сопоставления с калибровочными пиками

        for peak in lib_peaks:
            is_standard = False
            for cal_peak in peak_locations:
                if abs(peak - cal_peak) < tolerance:
                    st_peaks.append(peak)
                    st_length.append(peak)
                    is_standard = True
                    break

            if not is_standard:
                library_peaks.append(peak)
                LibPeakLocations.append(peak)

        st_peaks = np.array(st_peaks)
        st_length = np.array(st_length)
        library_peaks = np.array(library_peaks)
        LibPeakLocations = np.array(LibPeakLocations)

        # Длины фрагментов для пиков библиотеки
        lib_length = mainCorr[library_peaks] if len(library_peaks) > 0 else np.array([])

        # Расчет площадей и концентраций для пиков библиотеки
        GLAreas = []
        peaksCorr = []
        areaCorr = []
        molarity = []

        for peak in library_peaks:
            left = max(0, peak - 15)
            right = min(len(denoised_data), peak + 15)
            area = np.trapz(denoised_data[left:right])
            GLAreas.append(area * 1e7)

            length = mainCorr[peak]
            peaksCorr.append(length)

            # Расчет концентрации на основе калибровочной кривой
            # Используем линейную интерполяцию между известными стандартами
            if len(sizes) > 0 and len(concentrations) > 0:
                conc = np.interp(area, led_area := self._calculate_areas(denoised_data, st_length),
                                 concentrations, left=0, right=0)
                areaCorr.append(conc)

                # Молярность (пмоль/л)
                MW_bp = 650
                mol = (conc / (length * MW_bp)) * 1e9 if length > 0 else 0
                molarity.append(mol)
            else:
                areaCorr.append(0)
                molarity.append(0)

        GLAreas = np.array(GLAreas)
        peaksCorr = np.array(peaksCorr)
        areaCorr = np.array(areaCorr)
        molarity = np.array(molarity)

        # Максимальный пик библиотеки
        if len(library_peaks) > 0:
            max_idx = np.argmax(denoised_data[library_peaks])
            maxLibPeak = peaksCorr[max_idx]
            maxLibValue = library_peaks[max_idx]
        else:
            maxLibPeak = 0
            maxLibValue = 0

        # Общие характеристики библиотеки
        totalLibArea = np.sum(GLAreas)
        totalLibConc = np.sum(areaCorr)
        totalLibMolarity = np.sum(molarity)

        # Подготовка массивов для визуализации
        t_unrecognized_peaks = t_main[unrecognized_peaks] if len(unrecognized_peaks) > 0 else np.array([])
        t_final_locations = t_main[library_peaks] if len(library_peaks) > 0 else np.array([])

        # Значения для подписей на графике
        stp = np.round(mainCorr[st_length]).astype(int) if len(st_length) > 0 else np.array([])
        hpx = np.round(peaksCorr).astype(int)
        unr = np.round(mainCorr[unrecognized_peaks]).astype(int) if len(unrecognized_peaks) > 0 else np.array([])

        # Данные для заливки (fill)
        x_fill, y_fill, x_Lib_fill, y_Lib_fill = self._prepare_fill_data(
            denoised_data, st_length, library_peaks
        )

        return (t_main, denoised_data, st_peaks, st_length, t_unrecognized_peaks,
                unrecognized_peaks, lib_length, LibPeakLocations, t_final_locations,
                library_peaks, hpx, unr, stp, mainCorr, GLAreas, peaksCorr,
                library_peaks, areaCorr, molarity, maxLibPeak, maxLibValue,
                totalLibArea, totalLibConc, totalLibMolarity, x_fill, y_fill,
                x_Lib_fill, y_Lib_fill)

    def _calculate_areas(self, data, peaks):
        """Вспомогательная функция для расчета площадей"""
        areas = []
        for peak in peaks:
            left = max(0, int(peak) - 15)
            right = min(len(data), int(peak) + 15)
            area = np.trapz(data[left:right])
            areas.append(area * 1e7)
        return np.array(areas)

    def _prepare_fill_data(self, data, st_peaks, lib_peaks):
        """Подготовка данных для заливки областей под пиками"""
        x_fill = []
        y_fill = []
        x_Lib_fill = []
        y_Lib_fill = []

        # Заливка для стандартных пиков
        for peak in st_peaks:
            left = max(0, int(peak) - 20)
            right = min(len(data), int(peak) + 20)
            x_fill.extend(range(left, right))
            y_fill.extend(data[left:right])

        # Заливка для пиков библиотеки
        for peak in lib_peaks:
            left = max(0, int(peak) - 20)
            right = min(len(data), int(peak) + 20)
            x_Lib_fill.extend(range(left, right))
            y_Lib_fill.extend(data[left:right])

        return (np.array(x_fill), np.array(y_fill),
                np.array(x_Lib_fill), np.array(y_Lib_fill))

    def _empty_gl_result(self):
        """Возврат пустого результата для GLFind"""
        empty = np.array([])
        return (empty, empty, empty, empty, empty, empty, empty, empty, empty,
                empty, empty, empty, empty, empty, empty, empty, empty, empty,
                empty, 0, 0, 0, 0, 0, empty, empty, empty, empty)

    def create_gui(self):
        """Создание GUI для отображения графиков"""
        self.root = tk.Tk()
        self.root.title('Обработка файлов FRF')
        self.root.geometry('1400x900')

        self.selected_standard_index = None
        self.genlib_selections = [False] * len(self.GenLib_titles)

        # Левая панель
        left_frame = tk.Frame(self.root, width=250)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=10, pady=10)
        left_frame.pack_propagate(False)

        # Стандарты длин
        tk.Label(left_frame, text='Стандарты длин', font=('Arial', 14, 'bold')).pack()

        self.standard_listbox = tk.Listbox(left_frame, height=10)
        self.standard_listbox.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        for title in self.SizeStandard_titles:
            self.standard_listbox.insert(tk.END, title)
        self.standard_listbox.bind('<<ListboxSelect>>', self.on_standard_select)

        # Геномные библиотеки
        tk.Label(left_frame, text='Геномные библиотеки',
                 font=('Arial', 14, 'bold')).pack(pady=(10, 5))

        # Фрейм для чекбоксов с прокруткой
        genlib_container = tk.Frame(left_frame)
        genlib_container.pack(fill=tk.BOTH, expand=True)

        canvas = tk.Canvas(genlib_container)
        scrollbar = tk.Scrollbar(genlib_container, orient="vertical", command=canvas.yview)
        self.genlib_frame = tk.Frame(canvas)

        self.genlib_frame.bind("<Configure>",
                               lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.genlib_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        # Кнопка "Выбрать всё"
        self.select_all_var = tk.BooleanVar()
        tk.Checkbutton(self.genlib_frame, text='Выбрать всё',
                       variable=self.select_all_var,
                       command=self.select_all_genlibs).pack(anchor=tk.W)

        # Создание чекбоксов для каждой библиотеки
        self.genlib_vars = []
        for i, title in enumerate(self.GenLib_titles):
            var = tk.BooleanVar()
            self.genlib_vars.append(var)

            frame = tk.Frame(self.genlib_frame)
            frame.pack(fill=tk.X, pady=2)

            cb = tk.Checkbutton(frame, variable=var, command=self.update_select_all)
            cb.pack(side=tk.LEFT)

            btn = tk.Button(frame, text=title, command=lambda idx=i: self.plot_genlib(idx),
                            anchor='w', justify='left')
            btn.pack(side=tk.LEFT, fill=tk.X, expand=True)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Кнопка "Анализ"
        analyze_btn = tk.Button(left_frame, text='Анализ', font=('Arial', 14, 'bold'),
                                command=self.analyze_data, bg='lightblue', height=2)
        analyze_btn.pack(pady=20, fill=tk.X)

        # Правая панель для графиков
        right_frame = tk.Frame(self.root)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Верхний график - стандарты длин
        top_frame = tk.Frame(right_frame)
        top_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 5))

        self.fig_standard = Figure(figsize=(10, 4), dpi=100)
        self.ax_standard = self.fig_standard.add_subplot(111)
        self.ax_standard.set_title('График стандарта длин')
        self.canvas_standard = FigureCanvasTkAgg(self.fig_standard, master=top_frame)
        self.canvas_standard.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Кнопка "Отчёт" для стандарта
        report_std_btn = tk.Button(top_frame, text='Отчёт',
                                   command=self.show_calibration_curve)
        report_std_btn.pack(side=tk.BOTTOM, anchor='e', padx=5, pady=5)

        # Нижний график - геномные библиотеки
        bottom_frame = tk.Frame(right_frame)
        bottom_frame.pack(fill=tk.BOTH, expand=True, pady=(5, 0))

        self.fig_genlib = Figure(figsize=(10, 4), dpi=100)
        self.ax_genlib = self.fig_genlib.add_subplot(111)
        self.ax_genlib.set_title('График геномной библиотеки')
        self.canvas_genlib = FigureCanvasTkAgg(self.fig_genlib, master=bottom_frame)
        self.canvas_genlib.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Кнопка "Отчёт" для библиотеки
        report_gl_btn = tk.Button(bottom_frame, text='Отчёт',
                                  command=self.show_genlib_report)
        report_gl_btn.pack(side=tk.BOTTOM, anchor='e', padx=5, pady=5)

        self.root.mainloop()

    def select_all_genlibs(self):
        """Выбрать/снять все геномные библиотеки"""
        value = self.select_all_var.get()
        for var in self.genlib_vars:
            var.set(value)

    def update_select_all(self):
        """Обновить состояние чекбокса 'Выбрать всё'"""
        all_selected = all(var.get() for var in self.genlib_vars)
        self.select_all_var.set(all_selected)

    def on_standard_select(self, event):
        """Обработка выбора стандарта длин"""
        selection = self.standard_listbox.curselection()
        if selection:
            self.selected_standard_index = selection[0]
            self.plot_size_standard(self.selected_standard_index)

    def plot_size_standard(self, idx):
        """Построение графика стандарта длин"""
        self.ax_standard.clear()

        if idx >= len(self.SizeStandard_data):
            return

        data = self.SizeStandard_data[idx]
        sizes = self.Sizes[idx]

        # Найти пики
        peaks, led_area, ZrRef, SD_molarity = self.SDFind1_2(
            data, sizes, self.ReleaseTimes[idx], self.Concentrations[idx]
        )

        # Сохранить для использования в отчетах
        self.current_std_data = {
            'data': ZrRef,
            'peaks': peaks,
            'sizes': sizes,
            'led_area': led_area,
            'SD_molarity': SD_molarity,
            'concentrations': self.Concentrations[idx]
        }

        x = np.arange(len(ZrRef))
        self.ax_standard.plot(x, ZrRef, linewidth=2, label='Интенсивность')

        # Отметка пиков
        self.ax_standard.stem(peaks, ZrRef[peaks], linefmt='r-', markerfmt='ro',
                              basefmt=' ', label='Пики')

        # Добавление подписей к пикам
        for i, peak in enumerate(peaks):
            if i < len(sizes):
                self.ax_standard.text(peak, ZrRef[peak] * 1.05, f'{int(sizes[i])}',
                                      verticalalignment='bottom',
                                      horizontalalignment='right',
                                      fontsize=10)

        self.ax_standard.set_xticks(peaks)
        self.ax_standard.set_xticklabels([str(int(s)) for s in sizes[:len(peaks)]])
        self.ax_standard.set_xlabel('Длина фрагментов, пн', fontsize=12)
        self.ax_standard.set_ylabel('Интенсивность', fontsize=12)
        self.ax_standard.set_title(f'Стандарт длин: {self.SizeStandard_titles[idx]}',
                                   fontsize=14)
        self.ax_standard.grid(True, alpha=0.3)
        self.ax_standard.set_xlim(0, len(ZrRef))
        self.ax_standard.set_ylim(0, np.max(ZrRef) * 1.1)

        self.fig_standard.tight_layout()
        self.canvas_standard.draw()

    def plot_genlib(self, idx):
        """Построение графика геномной библиотеки"""
        self.ax_genlib.clear()

        if idx >= len(self.GenLib_data):
            return

        data = self.GenLib_data[idx]
        x = np.arange(len(data))

        self.ax_genlib.plot(x, data, linewidth=2, label='Сигнал')
        self.ax_genlib.set_xlabel('Время, точки', fontsize=12)
        self.ax_genlib.set_ylabel('Интенсивность', fontsize=12)
        self.ax_genlib.set_title(f'Геномная библиотека: {self.GenLib_titles[idx]}',
                                 fontsize=14)
        self.ax_genlib.grid(True, alpha=0.3)

        self.fig_genlib.tight_layout()
        self.canvas_genlib.draw()

    def analyze_data(self):
        """Анализ выбранных данных"""
        if self.selected_standard_index is None:
            messagebox.showerror('Ошибка', 'Выберите стандарт длины для анализа!')
            return

        selected_indices = [i for i, var in enumerate(self.genlib_vars) if var.get()]

        if not selected_indices:
            messagebox.showerror('Ошибка', 'Выберите хотя бы одну геномную библиотеку!')
            return

        idx = self.selected_standard_index
        data = self.SizeStandard_data[idx]
        sizes = self.Sizes[idx]
        release_times = self.ReleaseTimes[idx]
        concentrations = self.Concentrations[idx]

        # Анализ стандарта длин
        peak, led_area, ZrRef, SD_molarity = self.SDFind1_2(
            data, sizes, release_times, concentrations
        )

        if len(peak) == 0:
            messagebox.showerror('Ошибка', 'Не удалось найти пики в стандарте длин!')
            return

        # Создание окна прогресса
        progress_window = tk.Toplevel(self.root)
        progress_window.title('Анализ файлов')
        progress_window.geometry('400x100')

        status_label = tk.Label(progress_window, text='Инициализация...', font=('Arial', 12))
        status_label.pack(pady=20)

        progress_bar = ttk.Progressbar(progress_window, length=350, mode='determinate')
        progress_bar.pack(pady=10)
        progress_bar['maximum'] = len(selected_indices)

        # Анализ геномных библиотек
        self.results = []
        errors_occurred = False
        error_log = []
        error_files = []

        for i, gl_idx in enumerate(selected_indices):
            try:
                status_label.config(text=f'Анализ файла: {self.GenLib_titles[gl_idx]}')
                progress_window.update()

                result = self.GLFind_2_3(
                    self.GenLib_data[gl_idx], peak, sizes, concentrations
                )

                # Проверка, что найдены пики библиотеки
                if len(result[16]) == 0:  # library_peaks
                    continue

                # Сохранение результата
                result_dict = {
                    't_main': result[0],
                    'denoised_data': result[1],
                    'st_peaks': result[2],
                    'st_length': result[3],
                    't_unrecognized_peaks': result[4],
                    'unrecognized_peaks': result[5],
                    'lib_length': result[6],
                    'LibPeakLocations': result[7],
                    't_final_locations': result[8],
                    'final_filtered_below_threshold_locations': result[9],
                    'hpx': result[10],
                    'unr': result[11],
                    'stp': result[12],
                    'mainCorr': result[13],
                    'GLAreas': result[14],
                    'peaksCorr': result[15],
                    'library_peaks': result[16],
                    'areaCorr': result[17],
                    'molarity': result[18],
                    'maxLibPeak': result[19],
                    'maxLibValue': result[20],
                    'totalLibArea': result[21],
                    'totalLibConc': result[22],
                    'totalLibMolarity': result[23],
                    'x_fill': result[24],
                    'y_fill': result[25],
                    'x_Lib_fill': result[26],
                    'y_Lib_fill': result[27]
                }
                self.results.append(result_dict)

                progress_bar['value'] = i + 1
                progress_window.update()

            except Exception as e:
                warnings.warn(f'Не удалось проанализировать файл: {self.GenLib_titles[gl_idx]}\n'
                              f'Причина: {str(e)}')
                errors_occurred = True
                error_log.append(f'Файл: {self.GenLib_titles[gl_idx]}\nОшибка: {str(e)}\n')
                error_files.append(self.GenLib_titles[gl_idx])
                continue

        progress_window.destroy()

        # Отчет об ошибках
        if errors_occurred:
            timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
            error_folder = os.path.join(os.path.expanduser('~'), 'Documents',
                                        'MATLAB', 'reports', 'error_reports',
                                        f'ошибки анализа ({timestamp})')
            os.makedirs(error_folder, exist_ok=True)

            report_path = os.path.join(error_folder, 'отчет_ошибок.txt')
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(f'Отчет об ошибках анализа\nДата и время: {timestamp}\n\n')
                for log in error_log:
                    f.write(log + '\n')

            msg_text = (f"Файл(ы) не были проанализированы:\n\n"
                        f"{chr(10).join(error_files)}\n\n"
                        f"Отчет сохранён в:\n{error_folder}")
            messagebox.showwarning('Ошибка анализа', msg_text)

            if len(error_files) == len(selected_indices):
                return

        # Показать результаты
        if self.results:
            self.show_results_window(idx, selected_indices, ZrRef, peak, sizes,
                                     concentrations, led_area, SD_molarity)
        else:
            messagebox.showinfo('Информация', 'Анализ завершен, но не найдено пиков в библиотеках')

    def show_calibration_curve(self):
        """Показать калибровочную кривую и таблицу"""
        if not hasattr(self, 'current_std_data'):
            messagebox.showwarning('Внимание', 'Сначала выберите стандарт длин!')
            return

        data = self.current_std_data

        # Создание окна
        window = tk.Toplevel(self.root)
        window.title(f"Стандарт длин: {self.SizeStandard_titles[self.selected_standard_index]}")
        window.geometry('800x600')

        # График калибровочной кривой
        fig = Figure(figsize=(8, 4), dpi=100)
        ax = fig.add_subplot(111)

        sizes = data['sizes']
        peaks = data['peaks']

        ax.scatter(sizes, peaks, s=50, label='Данные')

        # Полином 4-й степени
        p = np.polyfit(sizes, peaks, 4)
        x_fit = np.linspace(sizes.min(), sizes.max(), 100)
        y_fit = np.polyval(p, x_fit)
        ax.plot(x_fit, y_fit, 'r-', linewidth=2, label='Полином 4-й степени')

        ax.set_xlabel('Длина фрагментов, пн')
        ax.set_ylabel('Время выхода, с')
        ax.set_title('Калибровочная кривая')
        ax.grid(True, alpha=0.3)
        ax.legend()

        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=window)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Таблица
        table_frame = tk.Frame(window)
        table_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        columns = ('№', 'Длина, пн', 'Концентрация, нг/мкл',
                   'Молярность, нмоль/л', 'Время выхода, с', 'Площадь * 10^7')
        tree = ttk.Treeview(table_frame, columns=columns, show='headings', height=10)

        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=130, anchor='center')

        for i in range(len(sizes)):
            tree.insert('', tk.END, values=(
                i + 1,
                f"{int(sizes[i])}",
                f"{data['concentrations'][i]:.4f}",
                f"{data['SD_molarity'][i]:.4f}",
                f"{int(peaks[i])}",
                f"{int(data['led_area'][i])}"
            ))

        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscroll=scrollbar.set)

        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    def show_genlib_report(self):
        """Показать отчет по геномной библиотеке"""
        if not self.results:
            messagebox.showwarning('Внимание', 'Сначала выполните анализ!')
            return

        # Создание окна выбора библиотеки
        window = tk.Toplevel(self.root)
        window.title('Выберите библиотеку для отчета')
        window.geometry('400x300')

        listbox = tk.Listbox(window)
        listbox.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        for i, title in enumerate(self.GenLib_titles):
            if any(var.get() for var in self.genlib_vars):
                listbox.insert(tk.END, title)

        def show_report():
            selection = listbox.curselection()
            if not selection:
                return

            idx = selection[0]
            if idx >= len(self.results):
                return

            self._show_genlib_table(idx)
            window.destroy()

        btn = tk.Button(window, text='Показать отчет', command=show_report)
        btn.pack(pady=10)

    def _show_genlib_table(self, idx):
        """Показать таблицу с данными библиотеки"""
        result = self.results[idx]

        window = tk.Toplevel(self.root)
        window.title(f"Геномная библиотека: {self.GenLib_titles[idx]}")
        window.geometry('900x400')

        # Первая таблица - данные по пикам
        frame1 = tk.Frame(window)
        frame1.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        tk.Label(frame1, text='Данные по пикам', font=('Arial', 12, 'bold')).pack()

        columns1 = ('№', 'Длина, пн', 'Концентрация, нг/мкл',
                    'Молярность, нмоль/л', 'Время выхода, с', 'Площадь * 10^7')
        tree1 = ttk.Treeview(frame1, columns=columns1, show='headings', height=8)

        for col in columns1:
            tree1.heading(col, text=col)
            tree1.column(col, width=140, anchor='center')

        for i in range(len(result['peaksCorr'])):
            tree1.insert('', tk.END, values=(
                i + 1,
                f"{int(result['peaksCorr'][i])}",
                f"{result['areaCorr'][i]:.4f}",
                f"{result['molarity'][i]:.4f}",
                f"{int(result['library_peaks'][i])}",
                f"{int(result['GLAreas'][i])}"
            ))

        tree1.pack(fill=tk.BOTH, expand=True)

        # Вторая таблица - общие характеристики
        frame2 = tk.Frame(window)
        frame2.pack(fill=tk.BOTH, padx=10, pady=5)

        tk.Label(frame2, text='Общие характеристики', font=('Arial', 12, 'bold')).pack()

        columns2 = ('Параметр', 'Значение')
        tree2 = ttk.Treeview(frame2, columns=columns2, show='headings', height=3)

        for col in columns2:
            tree2.heading(col, text=col)

        tree2.column('Параметр', width=400)
        tree2.column('Значение', width=200, anchor='center')

        tree2.insert('', tk.END, values=(
            'Длина максимального фрагмента, пн',
            f"{int(result['maxLibPeak'])}"
        ))
        tree2.insert('', tk.END, values=(
            'Концентрация геномной библиотеки, нг/мкл',
            f"{result['totalLibConc']:.4f}"
        ))
        tree2.insert('', tk.END, values=(
            'Молярность геномной библиотеки, пмоль/л',
            f"{result['totalLibMolarity']:.4f}"
        ))

        tree2.pack(fill=tk.BOTH)

    def show_results_window(self, std_idx, selected_indices, ZrRef, peak, sizes,
                            concentrations, led_area, SD_molarity):
        """Показать окно с результатами анализа"""
        results_window = tk.Toplevel(self.root)
        results_window.title('Результаты анализа')
        results_window.geometry('1400x900')

        # Левая панель с результатами
        left_frame = tk.Frame(results_window, width=250)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=10, pady=10)

        tk.Label(left_frame, text='Проанализированные библиотеки',
                 font=('Arial', 12, 'bold')).pack()

        result_listbox = tk.Listbox(left_frame)
        result_listbox.pack(fill=tk.BOTH, expand=True, pady=10)

        for idx in selected_indices:
            result_listbox.insert(tk.END, self.GenLib_titles[idx])

        def on_result_select(event):
            selection = result_listbox.curselection()
            if selection:
                self.plot_result(selection[0], results_ax, results_canvas,
                                 peak, sizes, ZrRef)

        result_listbox.bind('<<ListboxSelect>>', on_result_select)

        # Кнопка "Скачать отчёт"
        download_btn = tk.Button(left_frame, text='Скачать отчёт',
                                 font=('Arial', 12, 'bold'),
                                 command=lambda: self.download_report(std_idx, selected_indices),
                                 bg='lightgreen')
        download_btn.pack(pady=10, fill=tk.X)

        # Правая панель с графиком
        right_frame = tk.Frame(results_window)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        results_fig = Figure(figsize=(12, 8), dpi=100)
        results_ax = results_fig.add_subplot(111)
        results_canvas = FigureCanvasTkAgg(results_fig, master=right_frame)
        results_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Построить первый результат
        if self.results:
            self.plot_result(0, results_ax, results_canvas, peak, sizes, ZrRef)

    def plot_result(self, idx, ax, canvas, peak, sizes, ZrRef):
        """Построить график результата анализа"""
        if idx >= len(self.results):
            return

        result = self.results[idx]
        ax.clear()

        t_main = result['t_main']
        denoised_data = result['denoised_data']
        st_peaks = result['st_peaks']
        st_length = result['st_length']
        lib_length = result['lib_length']
        LibPeakLocations = result['LibPeakLocations']

        # Основной график
        ax.plot(t_main, denoised_data, linewidth=2, label='Сигнал')

        # Пики стандарта
        if len(st_length) > 0:
            ax.plot(st_peaks, denoised_data[st_length.astype(int)], 'rx',
                    markersize=10, label='Пики стандарта')

        # Пики библиотеки
        if len(LibPeakLocations) > 0:
            ax.scatter(lib_length, denoised_data[LibPeakLocations.astype(int)],
                       s=90, c='red', marker='o', edgecolors='k',
                       label='Пики библиотеки', zorder=5)

        # Заливка под пиками
        if len(result['x_Lib_fill']) > 0:
            ax.fill_between(result['x_Lib_fill'], 0, result['y_Lib_fill'],
                            alpha=0.3, color='red')

        ax.set_xticks(peak)
        ax.set_xticklabels([str(int(s)) for s in sizes])
        ax.set_xlabel('Длина фрагментов, пн', fontsize=12)
        ax.set_ylabel('Интенсивность', fontsize=12)
        ax.set_title(f'Результат анализа', fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_xlim(0, len(t_main))
        ax.set_ylim(0, np.max(denoised_data) * 1.1)

        canvas.figure.tight_layout()
        canvas.draw()

    def download_report(self, std_idx, selected_indices):
        """Скачать PDF отчет"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        default_folder = os.path.join(os.path.expanduser('~'), 'Documents',
                                      'MATLAB', 'reports')
        os.makedirs(default_folder, exist_ok=True)

        filename = filedialog.asksaveasfilename(
            initialdir=default_folder,
            initialfile=f'report_{timestamp}.pdf',
            defaultextension='.pdf',
            filetypes=[("PDF files", "*.pdf")]
        )

        if not filename:
            return

        try:
            self.export_pdf_report(filename, std_idx, selected_indices)
            messagebox.showinfo('Успех', f'Отчет сохранен:\n{filename}')
        except Exception as e:
            messagebox.showerror('Ошибка', f'Не удалось сохранить отчет:\n{str(e)}')

    def export_pdf_report(self, filepath, std_idx, selected_indices):
        """Экспорт PDF отчета"""
        doc = SimpleDocTemplate(filepath, pagesize=A4)
        story = []
        styles = getSampleStyleSheet()

        # Заголовок
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#003366'),
            spaceAfter=30,
            alignment=TA_CENTER
        )

        story.append(Paragraph('Отчет об анализе FRF файлов', title_style))
        story.append(Paragraph(f'Дата: {datetime.now().strftime("%d.%m.%Y %H:%M")}',
                               styles['Normal']))
        story.append(Spacer(1, 20))

        # Информация о стандарте длин
        story.append(Paragraph(f'<b>Стандарт длин:</b> {self.SizeStandard_titles[std_idx]}',
                               styles['Heading2']))

        # Таблица стандарта
        if hasattr(self, 'current_std_data'):
            data = self.current_std_data
            table_data = [['№', 'Длина, пн', 'Концентрация, нг/мкл',
                           'Молярность, нмоль/л', 'Площадь * 10^7']]

            for i in range(len(data['sizes'])):
                table_data.append([
                    str(i + 1),
                    f"{int(data['sizes'][i])}",
                    f"{data['concentrations'][i]:.4f}",
                    f"{data['SD_molarity'][i]:.4f}",
                    f"{int(data['led_area'][i])}"
                ])

            t = Table(table_data)
            t.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 10),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            story.append(t)
            story.append(PageBreak())

        # Информация о библиотеках
        for i, result in enumerate(self.results):
            story.append(Paragraph(f'<b>Геномная библиотека {i + 1}</b>',
                                   styles['Heading2']))

            # Таблица данных библиотеки
            table_data = [['№', 'Длина, пн', 'Концентрация, нг/мкл',
                           'Молярность, нмоль/л', 'Площадь * 10^7']]

            for j in range(len(result['peaksCorr'])):
                table_data.append([
                    str(j + 1),
                    f"{int(result['peaksCorr'][j])}",
                    f"{result['areaCorr'][j]:.4f}",
                    f"{result['molarity'][j]:.4f}",
                    f"{int(result['GLAreas'][j])}"
                ])

            t = Table(table_data)
            t.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 10),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            story.append(t)
            story.append(Spacer(1, 20))

            # Общие характеристики
            story.append(Paragraph('<b>Общие характеристики:</b>', styles['Normal']))
            summary_data = [
                ['Длина максимального фрагмента, пн', f"{int(result['maxLibPeak'])}"],
                ['Концентрация библиотеки, нг/мкл', f"{result['totalLibConc']:.4f}"],
                ['Молярность библиотеки, пмоль/л', f"{result['totalLibMolarity']:.4f}"]
            ]

            t2 = Table(summary_data)
            t2.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ('FONTSIZE', (0, 0), (-1, -1), 9)
            ]))
            story.append(t2)

            if i < len(self.results) - 1:
                story.append(PageBreak())

        doc.build(story)


def main():
    root = tk.Tk()
    root.withdraw()

    analyzer = FRFAnalyzer()
    analyzer.analyze_frf_files()


if __name__ == '__main__':
    main()
