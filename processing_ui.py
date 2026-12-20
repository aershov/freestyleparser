"""UI блоков обработки левой панели: «Область интереса» (ROI-редактор
на канве с кадром исходника) и «Настройки обработки» (параметры, слоумо,
режим, кнопки управления прогоном), их включение/выключение по наличию
исходников и processing.yaml папки дня. Вынесено из app.py без изменения
поведения.

Чистые функции - вверху модуля (покрыты тестами), методы приложения -
в ProcessingBlocksMixin (FreestyleParserApp наследует его). Mixin опирается
на атрибуты и методы приложения: left_inner, output_folder, selected_files,
processing_params, roi/roi_mode/roi_points, log, _attach_tooltip,
_sources_state, start_processing, stop_processing, run_ffmpeg_diagnostics,
_load_processing_state, _get_file_duration, _mode_speed_factor и др.
"""

import logging
import os
import re
import subprocess
import tkinter as tk
from tkinter import ttk

import yaml
from PIL import Image, ImageTk

import i18n
from utils import DEFAULT_PROCESSING_PARAMS, get_ffprobe_path, save_still


# === Чистые функции ===

CANVAS_HEIGHT = 240

# Шаг скана: выбор из фиксированных значений (качество/скорость)
SCAN_STEP_CHOICES = ['1/2', '1', '2']

def _scan_step_to_str(value):
    """Шаг скана (сек) -> строка комбобокса ('1/2', '1', '2')."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return '1'
    if abs(v - 0.5) < 1e-6:
        return '1/2'
    if abs(v - 2.0) < 1e-6:
        return '2'
    return '1'

def _scan_step_from_str(text):
    """Строка комбобокса ('1/2', '1', '2') -> шаг скана в секундах."""
    text = (text or '').strip()
    if text in ('1/2', '0.5'):
        return 0.5
    if text == '2':
        return 2.0
    return 1.0

_NUMBER_RE = re.compile(r'[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?')


def _wrap_to_width(label):
    """Перенос текста метки по её фактической ширине: с фиксированным
    wraplength на узкой панели строки обрезались с обоих краёв."""
    def on_configure(event):
        width = max(event.width - 4, 100)
        if int(str(label.cget('wraplength'))) != width:
            label.configure(wraplength=width)
    label.bind('<Configure>', on_configure, add='+')


def param_number(value):
    """Значение параметра из processing.yaml -> float или None, если это не
    число. Приложение пишет туда только числа; иное - ручная правка файла
    (пусто/None, текст, '2,5', true) - такое значение не применяется."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and _NUMBER_RE.fullmatch(value.strip()):
        return float(value.strip())
    return None


# клик ближе этого (px канвы) к первой точке замыкает зону входа
ZONE_CLOSE_PX = 8


def normalize_rect(roi):
    """Прямоугольник ROI (x1, y1, x2, y2) в процентах -> (L, T, R, B):
    левый верхний угол первым, как бы его ни тянули мышью (справа налево
    или снизу вверх). Иначе L > R и вырезка кадра frame[T:B, L:R] пустая -
    прогон падает. Нечисловые значения возвращаются как есть."""
    roi = tuple(roi)
    if len(roi) != 4 or not all(isinstance(v, (int, float)) for v in roi):
        return roi
    x1, y1, x2, y2 = roi
    return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


class ProcessingBlocksMixin:
    """Методы FreestyleParserApp для блоков «Область интереса» и
    «Настройки обработки»."""

    # === Построение блоков (вызываются из setup_ui) ===

    def _build_roi_block(self):
        """Блок «Область интереса» левой панели: режимы ROI + канва кадра."""
        self.frame_roi = tk.LabelFrame(self.left_inner, text=i18n.tr("Область интереса"))
        self.frame_roi.pack(pady=(6, 0), fill=tk.X)

        # Кнопки для переключения режимов ROI
        self.frame_roi_controls = tk.Frame(self.frame_roi)
        self.frame_roi_controls.pack(pady=5)
        
        self.button_rectangle_mode = tk.Button(self.frame_roi_controls, text=i18n.tr("Прямоугольник"),
                                              command=lambda: self.switch_roi_mode("rectangle"))
        self.button_rectangle_mode.pack(side=tk.LEFT, padx=5)
        self._attach_tooltip(self.button_rectangle_mode,
                             i18n.tr("Режим прямоугольника: растяните область мышью"))

        self.button_polygon_mode = tk.Button(self.frame_roi_controls, text=i18n.tr("Многоугольник"),
                                            command=lambda: self.switch_roi_mode("polygon"))
        self.button_polygon_mode.pack(side=tk.LEFT, padx=5)
        self._attach_tooltip(self.button_polygon_mode,
                             i18n.tr("Кликайте точки многоугольника, двойной клик - "
                                     "завершить,\nBackspace - убрать последнюю точку"))
        self.button_clear_roi = tk.Button(self.frame_roi_controls, text=i18n.tr("Очистить"),
                                         command=self.clear_roi)
        self.button_clear_roi.pack(side=tk.LEFT, padx=5)
        self._attach_tooltip(self.button_clear_roi, i18n.tr("Стереть область интереса"))
        self.button_entry_zone = tk.Button(self.frame_roi_controls, text=i18n.tr("Зона входа"),
                                           command=self.start_entry_zone)
        self.button_entry_zone.pack(side=tk.LEFT, padx=5)
        self._attach_tooltip(
            self.button_entry_zone,
            i18n.tr("Необязательно: обведите внутри ROI саму бочку/пену\n"
                    "(зелёный контур) - где лодка во время катания,\n"
                    "с запасом вниз, без улова. Попытку открывает только\n"
                    "атлет, чья лодка заехала в эту зону, - ждущие в улове\n"
                    "и проплывающие мимо не считаются. Дальше атлет\n"
                    "ведётся по всей ROI (петли, вылеты, перевороты).\n"
                    "Кликайте точки; замкнуть - двойной клик или клик\n"
                    "в первую точку; Backspace - убрать последнюю точку."))
        self.button_clear_zone = tk.Button(self.frame_roi_controls, text=i18n.tr("Сбросить зону"),
                                           command=self.clear_entry_zone)
        self.button_clear_zone.pack(side=tk.LEFT, padx=5)
        self._attach_tooltip(self.button_clear_zone,
                             i18n.tr("Стереть зону входа (зоной станет вся ROI)"))

        # подпись режима (для полигона не нужна - подсказка в тултипе кнопки)
        self.label_roi = tk.Label(self.frame_roi, text="")

        self.canvas = tk.Canvas(self.frame_roi, height=CANVAS_HEIGHT, bg="black")
        self.canvas.pack(pady=5, fill=tk.X)

        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<Double-Button-1>", self.finish_polygon)  # Двойной клик завершает многоугольник
        self.canvas.bind("<BackSpace>", self._roi_undo_point)  # Backspace убирает последнюю точку

    def _build_processing_block(self):
        """Блок «Настройки обработки» левой панели: параметры, слоумо,
        режим, прогресс и кнопки управления прогоном."""
        self.frame_output = tk.LabelFrame(self.left_inner, text=i18n.tr("Настройки обработки"))
        self.frame_output.pack(pady=(6, 0), fill=tk.X)
        # подсказка, когда обрабатывать нечего (нет файлов / нет исходников);
        # показывается/прячется в _apply_sources_state. Контейнер - первым,
        # чтобы подсказка стояла над параметрами (под шапкой сворачивания)
        self.sources_hint_box = tk.Frame(self.frame_output)
        self.sources_hint_box.pack(fill=tk.X)
        self.sources_hint_label = tk.Label(self.sources_hint_box, text='',
                                           justify=tk.LEFT, anchor='w',
                                           wraplength=440, font=('Arial', 9))
        _wrap_to_width(self.sources_hint_label)

        param_defs = [
            ('min_pause_duration', i18n.tr('Пауза между попытками')),
            ('min_attempt_duration', i18n.tr('Мин. длит. попытки')),
            ('attempt_start_padding', i18n.tr('Запас к началу')),
            ('attempt_end_padding', i18n.tr('Запас к концу')),
            ('min_detection_strength', i18n.tr('Мин. сила детекции (0-1)')),
            ('scan_interval', i18n.tr('Шаг скана, с')),
            ('scan_threshold', i18n.tr('Порог скана (0-1)')),
            ('precise_left_margin', i18n.tr('Поиск начала влево, с')),
        ]

        # описания + значения по умолчанию для тултипов
        param_hints = {
            'min_pause_duration':
                i18n.tr('Минимальная пауза между попытками, сек реального времени.\n'
                        'Меньше - попытки дробятся, больше - соседние сливаются.\n'
                        'С зоной входа: через неё закрывается попытка атлета,\n'
                        'который вне зоны стоит (сел в улово); не видно или\n'
                        'вне зоны в движении - держится max(пауза, 4 с).'),
            'min_attempt_duration':
                i18n.tr('Попытки короче отбрасываются, сек.\n'
                        'Больше - отсекаются случайные проходы мимо ROI.'),
            'attempt_start_padding':
                i18n.tr('Сколько секунд записать до начала попытки\n(запас на вход атлета в кадр).'),
            'attempt_end_padding':
                i18n.tr('Сколько секунд записать после попытки\n(запас на выбег).'),
            'min_detection_strength':
                i18n.tr('Минимальная сила сигнала детекции (0-1) для начала/продолжения попытки.\n'
                        'Меньше - ловит тусклые/далёкие появления, больше - строгость.'),
            'scan_interval':
                i18n.tr('Шаг сканирования: 1/2, 1 или 2 сек.\n'
                        'Меньше - точнее границы, больше сэмплов, дольше скан.\n'
                        'Если I-кадры файла реже шага - предупреждение и\n'
                        'рекомендация появятся в логе.'),
            'scan_threshold':
                i18n.tr('Порог YOLO при сканировании (0-1), ниже обычного анализа.\n'
                        'Меньше - больше кандидатов (в т.ч. ложных).'),
            'precise_left_margin':
                i18n.tr('Насколько влево от кандидата искать точное начало попытки, сек.'),
        }

        # Сетка параметров: подпись | поле | подпись | поле. Основные
        # параметры (паузы и запасы) видны всегда, параметры детекции и
        # скана - под переключателем «Дополнительно» (по умолчанию свёрнуты,
        # состояние запоминается в settings.yaml), чтобы кнопки управления
        # помещались без прокрутки левой панели.
        self.params_grid = tk.Frame(self.frame_output)
        self.params_grid.pack(fill=tk.X, padx=5, pady=(0, 2))
        # лишняя ширина уходит в пустую колонку справа: колонки полей с
        # weight на узкой панели сжимались, и числа были не видны
        self.params_grid.grid_columnconfigure(4, weight=1)
        basic_keys = ('min_pause_duration', 'min_attempt_duration',
                      'attempt_start_padding', 'attempt_end_padding')
        self._advanced_param_widgets = []

        self.param_vars = {}
        basic_i = adv_i = 0
        for key, label_text in param_defs:
            if key in basic_keys:
                row, col = basic_i // 2, (basic_i % 2) * 2
                basic_i += 1
            else:
                # строки 0-1 - основные, 2 - слоумо + «Дополнительно»
                row, col = 3 + adv_i // 2, (adv_i % 2) * 2
                adv_i += 1
            label = tk.Label(self.params_grid, text=label_text, anchor=tk.W)
            label.grid(row=row, column=col, sticky='w', padx=(0, 2), pady=1)
            var = tk.StringVar()
            if key == 'scan_interval':
                var.set(_scan_step_to_str(self.processing_params[key]))
                widget = ttk.Combobox(self.params_grid, textvariable=var,
                                      values=SCAN_STEP_CHOICES, width=4,
                                      state='readonly')
            else:
                var.set(str(self.processing_params[key]))
                widget = tk.Entry(self.params_grid, textvariable=var, width=5)
                self.params_grid.grid_columnconfigure(
                    col + 1, minsize=widget.winfo_reqwidth())
            widget.grid(row=row, column=col + 1, sticky='w',
                        padx=(0, 10 if col == 0 else 0), pady=1)
            if key not in basic_keys:
                self._advanced_param_widgets += [label, widget]
            self.param_vars[key] = var
            hint = param_hints.get(key, '')
            if hint:
                self._attach_tooltip(widget, hint + i18n.tr("\n\nПо умолчанию: {default}",
                                     default=DEFAULT_PROCESSING_PARAMS.get(key, '?')))

        # --- Отдельная попытка на каждого атлета (под «Дополнительно») ---
        self.split_athletes_var = tk.BooleanVar(
            value=bool(self.processing_params.get('split_athletes', 1.0)))
        self.check_split_athletes = tk.Checkbutton(
            self.params_grid, text=i18n.tr("Отдельная попытка на каждого атлета"),
            variable=self.split_athletes_var)
        self.check_split_athletes.grid(row=3 + (adv_i + 1) // 2, column=0,
                                       columnspan=4, sticky='w', pady=1)
        self._advanced_param_widgets.append(self.check_split_athletes)
        self.size_filter_var = tk.BooleanVar(
            value=bool(self.processing_params.get('size_filter', 1.0)))
        self.check_size_filter = tk.Checkbutton(
            self.params_grid, text=i18n.tr("Игнорировать слишком мелких и крупных"),
            variable=self.size_filter_var)
        self.check_size_filter.grid(row=4 + (adv_i + 1) // 2, column=0,
                                    columnspan=4, sticky='w', pady=1)
        self._advanced_param_widgets.append(self.check_size_filter)
        # --- Узнавать атлетов (2.x): видна всегда, под «Дополнительно» ---
        self.athletes_enabled_var = tk.BooleanVar(
            value=bool(self.processing_params.get('athletes_enabled', 0.0)))
        self.check_athletes_enabled = tk.Checkbutton(
            self.params_grid, text=i18n.tr("Узнавать атлетов"),
            variable=self.athletes_enabled_var,
            command=self._on_athletes_enabled_toggle)
        self.check_athletes_enabled.grid(row=20, column=0, columnspan=4,
                                         sticky='w', pady=1)
        self._attach_tooltip(
            self.check_athletes_enabled,
            i18n.tr("Запоминает внешность атлетов на этом компьютере, чтобы\n"
                    "подписывать попытки. Ничего не отправляется в интернет.\n\n"
                    "Скан разметок запоминает внешность атлета каждой\n"
                    "разметки; над разметками появляется лента «Атлеты дня»:\n"
                    "попытки сгруппированы по атлетам, группу можно назвать\n"
                    "и отметить для нарезки целиком."))
        self._attach_tooltip(
            self.check_split_athletes,
            i18n.tr("Если на споте несколько атлетов (второй зашёл, пока\n"
                    "первый катается, или сменил его без паузы), у каждого\n"
                    "своя попытка; попытки могут пересекаться по времени.\n"
                    "Выключено - одна общая попытка, пока на споте кто-то есть."))
        self._attach_tooltip(
            self.check_size_filter,
            i18n.tr("Страховка: скан запоминает типичный размер атлета\n"
                    "в зоне входа и пропускает тех, кто втрое меньше\n"
                    "(далеко за спотом) или втрое больше (проходит у\n"
                    "камеры). Первые ~15 сэмплов попыток фильтр учится;\n"
                    "выученное хранится с ROI дня. Кто на споте, а кто\n"
                    "ждёт в улове, решает зона входа, а не размер."))

        # --- Слоумо: чекбокс + коэффициент, справа - «Дополнительно» ---
        slowmo_box = tk.Frame(self.params_grid)
        slowmo_box.grid(row=2, column=0, columnspan=2, sticky='w', pady=1)
        self.slowmo_var = tk.BooleanVar(value=False)
        self.check_slowmo = tk.Checkbutton(
            slowmo_box, text=i18n.tr("Слоумо"), variable=self.slowmo_var,
            command=self.on_slowmo_toggle)
        self.check_slowmo.pack(side=tk.LEFT)
        self.slowmo_combo_var = tk.StringVar(value='1/4')
        self.slowmo_combo = ttk.Combobox(
            slowmo_box, textvariable=self.slowmo_combo_var,
            values=('1/4', '1/8'), width=4, state='disabled')
        self.slowmo_combo.pack(side=tk.LEFT, padx=(2, 0))
        self._attach_tooltip(self.check_slowmo,
                             i18n.tr("Запись в слоумо (например, 96 к/с). Вырезанные\n"
                                     "файлы будут обычной скорости, попытки и\n"
                                     "параметры считаются в реальных секундах."))
        self._attach_tooltip(self.slowmo_combo, i18n.tr("Во сколько раз запись замедлена"))

        self.advanced_toggle = tk.Label(self.params_grid, text='', cursor='hand2',
                                        fg='#0b57d0', anchor=tk.W)
        self.advanced_toggle.grid(row=2, column=2, columnspan=2, sticky='w', pady=1)
        self.advanced_toggle.bind('<Button-1>', lambda e: self._toggle_advanced_params())
        self._attach_tooltip(self.advanced_toggle,
                             i18n.tr("Параметры детекции и сканирования"))
        ui = (getattr(self, 'settings', None) or {}).get('ui', {})
        self._set_advanced_params_visible(bool(ui.get('processing_advanced_open', False)))

        # --- Стратегия обработки: комбобокс с человеко-сценариями ---
        strategy_frame = tk.Frame(self.frame_output)
        strategy_frame.pack(fill=tk.X, padx=5, pady=(2, 0))
        tk.Label(strategy_frame, text=i18n.tr("Режим:")).pack(side=tk.LEFT, padx=(0, 5))
        self.strategy_var = tk.StringVar(
            value=i18n.tr(self.STRATEGY_MODES[0][1]))
        self._last_mode_code = 'manual'  # для смены языка (лейблы не парсятся)
        self.strategy_combo = ttk.Combobox(
            strategy_frame, textvariable=self.strategy_var, state='readonly',
            values=[self._strategy_display(code)
                    for code, _l, _d, _f in self.STRATEGY_MODES])
        self.strategy_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.strategy_combo.bind('<<ComboboxSelected>>',
                                 lambda e: self.on_strategy_change())
        # строка-подсказка: описание режима + оценка времени
        self.strategy_hint_var = tk.StringVar(value='')
        strategy_hint = tk.Label(self.frame_output, textvariable=self.strategy_hint_var,
                                 fg='#777', font=('Arial', 8), justify=tk.LEFT,
                                 anchor='w', wraplength=440)
        strategy_hint.pack(fill=tk.X, padx=8)
        _wrap_to_width(strategy_hint)
        # комбобокс режима и подсказка - StringVar, ui_tr их не отслеживает:
        # переводим заново при смене языка
        i18n.on_language_changed(self._retranslate_strategy)
        self._update_strategy_hint()

        # --- Управление процессом ---
        control_inner = tk.Frame(self.frame_output)
        control_inner.pack(fill=tk.X, pady=(4, 2))

        self.button_process = tk.Button(control_inner, text=i18n.tr("Обработать"), command=self.start_processing)
        self.button_process.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        self._attach_tooltip(self.button_process,
                             i18n.tr("Обработать выбранные файлы в режиме, выбранном выше:\n"
                                     "скан кандидатов или сохранение попыток"))

        # Диагностика ffmpeg/стриминга: проверяет, отдаёт ли ffmpeg I-кадры
        # для выбранных файлов (кейс v1.3.22: 0 I-кадров -> пустой прогон)
        self.button_diagnostics = tk.Button(control_inner, text="🩺", width=3,
                                            command=self.run_ffmpeg_diagnostics)
        self.button_diagnostics.pack(side=tk.LEFT, padx=2)
        self._attach_tooltip(self.button_diagnostics,
                             i18n.tr("Проверить ffmpeg на выбранных файлах: версия,\n"
                                     "I-кадры через стриминговый пайп (10с на файл).\n"
                                     "Результат - в лог"))

        # «Заново» появляется рядом с «Продолжить»: сброс точки продолжения,
        # журнал попыток очищается, нарезка с попытки №1 с перезаписью
        self.button_restart = tk.Button(control_inner, text=i18n.tr("⟲ Заново"),
                                        command=lambda: self.start_processing(force_restart=True))
        self._attach_tooltip(self.button_restart,
                             i18n.tr("Начать прогон с нуля: сбросить точку продолжения,\n"
                                     "очистить журнал попыток, резать с №1 с перезаписью"))

        self.button_stop = tk.Button(control_inner, text=i18n.tr("Остановить"), state=tk.DISABLED, command=self.stop_processing)
        self.button_stop.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        self._attach_tooltip(self.button_stop, i18n.tr("Остановить обработку"))

        # Прогресс + строка статуса (файл, ETA) - под кнопками и только пока
        # идёт работа (_sync_progress_area): в простое место не занимают,
        # а кнопки при старте не сдвигаются. Контейнер упакован всегда,
        # прячутся его дети - так сворачивание панели их не теряет.
        self.progress_box = tk.Frame(self.frame_output)
        self.progress_box.pack(fill=tk.X)
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(self.progress_box, variable=self.progress_var,
                                            maximum=100)
        # имя текущего файла + ETA (заполняется при обработке)
        self.progress_info_var = tk.StringVar()
        self.progress_info_label = tk.Label(self.progress_box,
                                            textvariable=self.progress_info_var,
                                            fg='#555', font=('Arial', 8), anchor=tk.W)


    def _set_advanced_params_visible(self, visible):
        """Показывает/прячет строки параметров детекции и скана."""
        self._advanced_open = bool(visible)
        for w in self._advanced_param_widgets:
            if visible:
                w.grid()
            else:
                w.grid_remove()
        self.advanced_toggle.config(
            text=i18n.tr("Дополнительно ▾") if visible else i18n.tr("Дополнительно ▸"))

    def _toggle_advanced_params(self):
        """Клик по «Дополнительно»: свернуть/развернуть и запомнить."""
        self._set_advanced_params_visible(not getattr(self, '_advanced_open', False))
        settings = getattr(self, 'settings', None)
        if isinstance(settings, dict):
            settings.setdefault('ui', {})['processing_advanced_open'] = self._advanced_open
            self._save_settings()

    def _sync_progress_area(self):
        """Прогресс-бар и строка статуса видны только во время работы."""
        box = getattr(self, 'progress_box', None)
        if box is None:
            return
        busy = self._run_busy()
        shown = bool(self.progress_bar.winfo_manager())
        if busy and not shown:
            self.progress_bar.pack(fill=tk.X, pady=(2, 0))
            self.progress_info_label.pack(fill=tk.X)
        elif not busy and shown:
            self.progress_bar.pack_forget()
            self.progress_info_label.pack_forget()
            # у Tk контейнер без упакованных детей сам не сжимается
            box.configure(height=1)

    # === Наличие исходников: блок обработки живой, только если есть
    # что обрабатывать (прошлая тренировка без флешки - только просмотр) ===

    def _set_tree_state(self, widget, enabled, skip=()):
        """Включает/выключает все контролы внутри widget (рекурсивно)."""
        for w in widget.winfo_children():
            if w in skip:
                continue
            try:
                if isinstance(w, ttk.Combobox):
                    w.config(state='readonly' if enabled else 'disabled')
                elif isinstance(w, (tk.Button, tk.Entry, tk.Checkbutton, tk.Label)):
                    w.config(state=tk.NORMAL if enabled else tk.DISABLED)
            except tk.TclError:
                pass
            self._set_tree_state(w, enabled, skip)

    def _apply_sources_state(self):
        """Блоки «Область интереса» и «Настройки обработки» доступны только
        при наличии исходников на диске. Без них - серые с подсказкой;
        попытки, атлеты, экспорт работают по готовым клипам как обычно."""
        if not hasattr(self, 'frame_output') or not hasattr(self, 'sources_hint_label'):
            return
        state, missing, total = self._sources_state()
        enabled = state in ('ok', 'partial')
        if state == 'none':
            hint, color = i18n.tr("Выберите файлы тренировки в блоке «Файлы» - "
                                  "после этого можно задать область интереса "
                                  "и запустить обработку"), '#777777'
        elif state == 'missing':
            hint, color = i18n.tr("Исходные видео этой тренировки не найдены "
                                  "(флешка не подключена?) - обработка недоступна. "
                                  "Готовые попытки можно смотреть и размечать как "
                                  "обычно. Подключите носитель - блок включится сам."), \
                '#c62828'
        elif state == 'partial':
            hint, color = i18n.tr("Нет на диске: {missing} из {total} файлов - "
                                  "при обработке они будут пропущены",
                                  missing=missing, total=total), '#ef6c00'
        else:
            hint, color = '', None
        lbl = self.sources_hint_label
        if hint:
            lbl.config(text=hint, fg=color, state=tk.NORMAL)
            if not lbl.winfo_manager():
                lbl.pack(fill=tk.X, padx=8, pady=(2, 4))
        elif lbl.winfo_manager():
            lbl.pack_forget()
            # пустой контейнер Tk сам не сжимает - без этого над
            # параметрами оставалась полоса высотой со старую подсказку
            self.sources_hint_box.configure(height=1)
        # пока идёт обработка/нарезка кнопками управляют воркеры
        if self.processing or self.scan_running or self.cut_running:
            return
        self._roi_locked = not enabled
        self._set_tree_state(self.frame_roi_controls, enabled)
        # шапка сворачивания панели (кнопка −/+) остаётся живой
        header = getattr(self.frame_output, '_collapse_header', None)
        self._set_tree_state(self.frame_output, enabled,
                             skip=(lbl, self.button_stop, header))
        if enabled:
            # комбобокс слоумо живой только при включённом чекбоксе
            self.slowmo_combo.config(
                state='readonly' if self.slowmo_var.get() else 'disabled')
        if not hasattr(self, '_frame_fg'):
            self._frame_fg = self.frame_output.cget('fg')
        fg = self._frame_fg if enabled else '#999999'
        self.frame_output.config(fg=fg)
        self.frame_roi.config(fg=fg)


    # === Режим обработки (комбобокс) и кнопка «Обработать»/«Продолжить» ===

    # Режимы обработки: (код, подпись, описание для подсказки, дефолтный
    # множитель оценки времени до первой калибровки)
    STRATEGY_MODES = [
        ('manual', "Сканирование попыток (без сохранения)",
         "Кейфрейм-скан: кандидаты с превью; сохраняете точечно "
         "через «Нарезать»", 1.0),
        ('attempts', "Сохранение попыток (нужно место)",
         "Нарезка + определение атлетов в попытках: экспорт по людям "
         "(медленнее: атрибутика атлетов)", 38.0),
    ]

    def _mode_label(self, mode):
        for code, label, _desc, _f in self.STRATEGY_MODES:
            if code == mode:
                return i18n.tr(label)
        return mode

    def _strategy_disk_gb(self):
        """Суммарный размер выбранных исходников (ГБ) - прикидка места
        под нарезку (stream copy ~ размер исходника)."""
        total = 0
        for f in self.selected_files:
            try:
                if isinstance(f, str) and os.path.isfile(f):
                    total += os.path.getsize(f)
            except OSError:
                pass
        return total / 1e9

    def _strategy_display(self, code):
        """Дисплей-лейбл режима: базовое название + суффикс скорости
        и требование по диску (N = суммарный размер исходников)."""
        base = self._mode_label(code)
        gb = self._strategy_disk_gb()
        if code == 'manual':
            # нарезки нет - место нужно только под сохранённые попытки
            return base + i18n.tr(" + диск только под сохранённые попытки")
        if gb > 0:
            size = i18n.tr("{n:.0f} ГБ", n=gb) if gb >= 10 else i18n.tr("{n:.1f} ГБ", n=gb)
            return base + i18n.tr(" + диск до {size}", size=size)
        return base

    def _refresh_strategy_values(self):
        """Перестраивает пункты комбобокса (суффикс диска зависит от выбора
        файлов); выбранная опция сохраняется по коду режима."""
        if not hasattr(self, 'strategy_combo') or self.strategy_combo is None:
            return
        cur = self._strategy()
        values = [self._strategy_display(code) for code, _l, _d, _f in self.STRATEGY_MODES]
        self.strategy_combo['values'] = values
        if cur in [code for code, _l, _d, _f in self.STRATEGY_MODES]:
            self.strategy_var.set(self._strategy_display(cur))

    def _strategy(self):
        """Режим из комбобокса: код 'manual'|'attempts'.
        Коды сохранены для совместимости processing.yaml и
        processing_state.yaml."""
        if not hasattr(self, 'strategy_var') or self.strategy_var is None:
            return 'manual'
        label = self.strategy_var.get()
        # дисплей-лейбл с динамическим суффиксом - сопоставляем по префиксу
        for code, lbl, _desc, _f in self.STRATEGY_MODES:
            if label.startswith(i18n.tr(lbl)):
                self._last_mode_code = code
                return code
        return getattr(self, '_last_mode_code', 'manual')

    def on_strategy_change(self):
        """Режим меняется - сохраняем конфиг, обновляем подсказку и
        пересматриваем применимость точки продолжения (режим прогона
        должен совпадать)"""
        self.save_processing_config()
        self._update_strategy_hint()
        self.update_process_button_state()

    def _retranslate_strategy(self):
        """Смена языка: комбобокс режима и подсказка переводятся заново
        (StringVar не отслеживается ui_tr). Текущий код режима берём из
        _last_mode_code - старый лейбл уже не матчится по префиксу."""
        if getattr(self, 'strategy_var', None) is None:
            return
        mode = getattr(self, '_last_mode_code', 'manual')
        self._refresh_strategy_values()
        self.strategy_var.set(self._strategy_display(mode))
        self._update_strategy_hint()

    def _update_strategy_hint(self):
        """Строка-подсказка под комбобоксом режима: описание + оценка времени
        для выбранных файлов."""
        if not hasattr(self, 'strategy_hint_var') or self.strategy_hint_var is None:
            return
        mode = self._strategy()
        entry = next((e for e in self.STRATEGY_MODES if e[0] == mode),
                     self.STRATEGY_MODES[0])
        desc = i18n.tr(entry[2])
        files = [f for f in self.selected_files if isinstance(f, str)]
        disk = ''
        if mode != 'manual' and files:
            gb = self._strategy_disk_gb()
            if gb > 0:
                size = i18n.tr("{n:.0f} ГБ", n=gb) if gb >= 10 else i18n.tr("{n:.1f} ГБ", n=gb)
                disk = i18n.tr(" · место: до {size}", size=size)
        if files:
            video_sec = sum(max(self._get_file_duration(f), 0.0) for f in files)
            if video_sec > 0:
                factor, src = self._mode_speed_factor(mode)
                est = factor * (video_sec / 60.0)  # фактор - сек на минуту видео
                hm = i18n.tr("~{m} мин", m=max(1, int(round(est / 60.0))))
                self.strategy_hint_var.set(
                    i18n.tr("{desc} · ~{eta} ({src}){disk}",
                            desc=desc, eta=hm, src=src, disk=disk))
                return
        self.strategy_hint_var.set(desc + disk)

    def update_process_button_state(self):
        """«Обработать» -> «Продолжить», если есть применимая точка
        продолжения прогона (state + тот же режим + те же файлы).
        Смена режима делает точку неприменимой: кнопка возвращается
        в «Обработать», это пишется в лог."""
        if not hasattr(self, 'button_process'):
            return
        if self.processing or self.scan_running or self.cut_running:
            return
        state = self._load_processing_state()
        if state and self._state_matches_files(state):
            if state.get('mode') == self._strategy():
                self.button_process.config(text=i18n.tr("Продолжить"))
                self.button_restart.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
                return
            self.log(i18n.tr("Точка продолжения сохранена для режима «{saved}», "
                             "а выбран режим «{cur}» - продолжение отменено, "
                             "кнопка сброшена в «Обработать»",
                             saved=self._mode_label(state.get('mode')),
                             cur=self._mode_label(self._strategy())))
        self.button_process.config(text=i18n.tr("Обработать"))
        self.button_restart.pack_forget()


    # === Параметры, слоумо и processing.yaml папки дня ===

    def _ui_slowmo_factor(self):
        """Коэффициент слоумо из UI: чекбокс + комбобокс ('1/4', '1/8')"""
        if self.slowmo_var and self.slowmo_var.get():
            try:
                return max(2, int(self.slowmo_combo_var.get().split('/')[1]))
            except (IndexError, ValueError):
                return 4
        return 1

    def _set_slowmo_ui(self, factor):
        """Выставляет чекбокс+комбобокс слоумо по коэффициенту (автодетект)"""
        factor = max(1, int(factor))
        self.slowmo_var.set(factor > 1)
        if factor > 1:
            self.slowmo_combo_var.set(f"1/{factor}")
        self.slowmo_combo.config(state='readonly' if factor > 1 else 'disabled')

    def on_slowmo_toggle(self):
        """Обработчик переключения чекбокса слоумо"""
        factor = self._ui_slowmo_factor()
        self.slowmo_combo.config(state='readonly' if factor > 1 else 'disabled')
        if factor > 1:
            self.log(i18n.tr("Режим слоумо включён: видео 1/{factor} скорости "
                             "(например, 96 к/с как 24 к/с). Попытки и параметры "
                             "считаются в реальных секундах, вырезанные файлы будут "
                             "обычной скорости.", factor=factor))
        else:
            self.log(i18n.tr("Режим слоумо выключен."))

    def _on_athletes_enabled_toggle(self):
        """«Узнавать атлетов»: параметр дня (processing.yaml) и лента
        «Атлеты дня» над разметками - сразу, без запуска скана."""
        self.processing_params['athletes_enabled'] = \
            1.0 if self.athletes_enabled_var.get() else 0.0
        if getattr(self, 'output_folder', None):
            self.save_processing_config()
            self._athletes_migrate_day()
        self.need_update_attempts = True

    def _sync_params_from_ui(self):
        """Считывает значения параметров из UI в processing_params"""
        for key, var in self.param_vars.items():
            if key == 'scan_interval':
                self.processing_params[key] = _scan_step_from_str(var.get())
                continue
            try:
                val = float(var.get())
                self.processing_params[key] = val
            except ValueError:
                self.log(i18n.tr("Некорректное значение параметра {key}: {value}", key=key, value=var.get()))
                var.set(str(self.processing_params[key]))
        if getattr(self, 'split_athletes_var', None) is not None:
            self.processing_params['split_athletes'] = \
                1.0 if self.split_athletes_var.get() else 0.0
        if getattr(self, 'size_filter_var', None) is not None:
            self.processing_params['size_filter'] = \
                1.0 if self.size_filter_var.get() else 0.0
        if getattr(self, 'athletes_enabled_var', None) is not None:
            self.processing_params['athletes_enabled'] = \
                1.0 if self.athletes_enabled_var.get() else 0.0

    def _sync_ui_from_params(self):
        """Обновляет UI из processing_params"""
        for key, var in self.param_vars.items():
            if key == 'scan_interval':
                var.set(_scan_step_to_str(self.processing_params[key]))
            else:
                var.set(str(self.processing_params[key]))
        if getattr(self, 'split_athletes_var', None) is not None:
            self.split_athletes_var.set(
                bool(self.processing_params.get('split_athletes', 1.0)))
        if getattr(self, 'size_filter_var', None) is not None:
            self.size_filter_var.set(bool(self.processing_params.get('size_filter', 1.0)))
        if getattr(self, 'athletes_enabled_var', None) is not None:
            self.athletes_enabled_var.set(
                bool(self.processing_params.get('athletes_enabled', 0.0)))

    def load_processing_config(self):
        """Загружает конфигурацию обработки из файла"""
        self.learned = None  # выученное сканом - своё у каждого дня
        # ползунок детализации групп атлетов - тоже свой у каждого дня
        import day_athletes as da
        self.athletes_group_level = da.load_group_level(
            os.path.dirname(self.processing_config_file))
        self.entry_zone = None
        if os.path.exists(self.processing_config_file):
            with open(self.processing_config_file, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}
                if 'processing-config' in config:
                    # Загружаем ROI
                    if 'roi' in config['processing-config']:
                        roi_data = config['processing-config']['roi']
                        if roi_data is not None:
                            if isinstance(roi_data, dict):
                                ez = roi_data.get('entry_zone')
                                if isinstance(ez, list) and len(ez) >= 3 and all(
                                        isinstance(p, (list, tuple)) and len(p) == 2
                                        for p in ez):
                                    self.entry_zone = [list(map(float, p)) for p in ez]
                                if 'rectangle' in roi_data:
                                    # tuple + нормализация: старые файлы могли
                                    # сохранить перевёрнутый прямоугольник
                                    self.roi = normalize_rect(roi_data['rectangle'])
                                    self.roi_mode = "rectangle"
                                elif 'polygon' in roi_data:
                                    raw_points = roi_data['polygon']
                                    if all(isinstance(p, (list, tuple)) and len(p) == 2 for p in raw_points):
                                        # Убеждаемся, что каждая точка является list, а не tuple
                                        self.roi = [list(p) for p in raw_points]
                                    elif len(raw_points) % 2 == 0 \
                                            and all(isinstance(v, (int, float)) for v in raw_points):
                                        # Восстановление "плоского" полигона [x1,y1,x2,y2,...]:
                                        # такой файл нельзя прочитать (падение на старте),
                                        # склеиваем скаляры обратно в пары точек
                                        self.roi = [[raw_points[i], raw_points[i + 1]]
                                                    for i in range(0, len(raw_points), 2)]
                                        self.log(i18n.tr("ROI в processing.yaml был сохранён в плоском формате - восстановлен"))
                                    else:
                                        self.log(i18n.tr("Некорректный ROI в processing.yaml - проигнорирован"),
                                                 logging.WARNING)
                                        self.roi = None
                                    self.roi_mode = "polygon"
                            # Поддержка старого формата для обратной совместимости
                            elif isinstance(roi_data, list):
                                if len(roi_data) == 4:  # Прямоугольник (две точки: x1,y1,x2,y2)
                                    self.roi = normalize_rect(roi_data)
                                    self.roi_mode = "rectangle"
                                elif len(roi_data) > 4 and all(isinstance(point, list) and len(point) == 2 for point in roi_data):  # Многоугольник (список точек)
                                    self.roi = roi_data
                                    self.roi_mode = "polygon"
                    
                    # Загружаем режим ROI только если roi не задан выше -
                    # иначе может возникнуть рассинхрон (плоский roi + polygon)
                    if 'roi_mode' in config['processing-config'] and self.roi is None:
                        self.roi_mode = config['processing-config']['roi_mode']

                    # Загружаем параметры обработки
                    if 'params' in config['processing-config']:
                        saved_params = config['processing-config']['params']
                        if not isinstance(saved_params, dict):
                            # «params:» без значений или не словарь (ручная правка)
                            saved_params = {}
                        for key in self.processing_params:
                            if key in saved_params:
                                value = param_number(saved_params[key])
                                if value is None:
                                    # нечисловое значение не роняет открытие
                                    # дня: берём значение по умолчанию
                                    value = float(DEFAULT_PROCESSING_PARAMS[key])
                                    self.log(i18n.tr("Некорректное значение параметра "
                                                     "{key} в processing.yaml: {value} - "
                                                     "взято значение по умолчанию {default}",
                                                     key=key, value=saved_params[key],
                                                     default=value),
                                             logging.WARNING)
                                self.processing_params[key] = value
                        self._sync_ui_from_params()

                    # Загружаем флаг слоумо (коэффициент из нового поля,
                    # для старых конфигов - 4 при включённом чекбоксе)
                    if self.slowmo_var is not None and 'slowmo_quarter' in config['processing-config']:
                        cfg = config['processing-config']
                        factor = int(cfg.get('slowmo_factor', 4)) if cfg.get('slowmo_quarter') else 1
                        self._set_slowmo_ui(factor)

                    # Загружаем режим обработки (комбобокс); легаси-коды
                    # 'auto'/'athletes' закрыты - маппим на ближайшие
                    if 'strategy' in config['processing-config']:
                        strategy = config['processing-config']['strategy']
                        legacy = {'auto': 'attempts', 'athletes': 'manual'}
                        strategy = legacy.get(strategy, strategy)
                        if strategy in ('manual', 'attempts'):
                            if hasattr(self, 'strategy_var') and self.strategy_var is not None:
                                self.strategy_var.set(self._strategy_display(strategy))
                                self._update_strategy_hint()

                    # выученное прошлым сканом (размер атлета, полоса попыток)
                    self.learned = config['processing-config'].get('learned')

                    # Восстанавливаем выбранные файлы этого дня
                    # (с сортировкой - в yaml мог остаться непредсказуемый порядок)
                    files = config['processing-config'].get('selected_files') or []
                    self._set_selected_files(files)

    def save_processing_config(self):
        """Сохраняет конфигурацию обработки в файл"""
        self._sync_params_from_ui()

        config = {
            'processing-config': {
                'roi_mode': self.roi_mode,
                'params': dict(self.processing_params),
                'slowmo_quarter': bool(self.slowmo_var.get()) if self.slowmo_var else False,
                'slowmo_factor': self._ui_slowmo_factor() if self.slowmo_var else 1,
                'scan_keyframes_only': True,
                'strategy': self._strategy(),
                'selected_files': [f for f in self.selected_files if isinstance(f, str)],
            }
        }
        
        # Сохраняем ROI в зависимости от режима
        if self.roi:
            if self.roi_mode == "rectangle":
                # Прямоугольник: сохраняем как list
                config['processing-config']['roi'] = {
                    'rectangle': list(self.roi)
                }
            elif self.roi_mode == "polygon":
                # Многоугольник: сохраняем как список точек
                # Убеждаемся, что каждая точка тоже является list, а не tuple
                polygon_points = []
                for point in self.roi:
                    if isinstance(point, tuple):
                        polygon_points.append(list(point))
                    else:
                        polygon_points.append(point)
                config['processing-config']['roi'] = {
                    'polygon': polygon_points
                }
        else:
            config['processing-config']['roi'] = None
        if self.roi and getattr(self, 'entry_zone', None):
            config['processing-config']['roi']['entry_zone'] = \
                [list(p) for p in self.entry_zone]
        if getattr(self, 'learned', None):
            config['processing-config']['learned'] = self.learned
        level = getattr(self, 'athletes_group_level', None)
        if level is not None:
            import day_athletes as da
            config['processing-config'][da.GROUP_LEVEL_KEY] = int(level)

        os.makedirs(os.path.dirname(self.processing_config_file), exist_ok=True)
        with open(self.processing_config_file, "w", encoding="utf-8") as f:
            yaml.dump(config, f, allow_unicode=True)


    # === Выученное сканом: размер атлета и полоса попыток ===

    def _roi_key(self):
        """ROI в виде, сравнимом с сохранённым в learned (списки чисел)."""
        if not self.roi:
            return None
        return [list(p) if isinstance(p, (list, tuple)) else p for p in self.roi]

    def _learned_seed(self):
        """Выученное прошлым сканом - стартовое значение фильтра «не на
        споте»; None, если его нет или ROI с тех пор изменился."""
        learned = getattr(self, 'learned', None)
        if not learned or learned.get('roi_mode') != self.roi_mode \
                or learned.get('roi') != self._roi_key() \
                or learned.get('entry_zone') != self._zone_key():
            return None
        return learned

    def _zone_key(self):
        zone = getattr(self, 'entry_zone', None)
        return [list(p) for p in zone] if zone else None

    def _store_learned(self, out):
        """Сохраняет выученное сканом в processing.yaml дня (только секцию
        learned - из рабочего потока, без чтения виджетов)."""
        if not out:
            return
        self.learned = dict(out, roi_mode=self.roi_mode, roi=self._roi_key(),
                            entry_zone=self._zone_key())
        path = self.processing_config_file
        try:
            config = {}
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    config = yaml.safe_load(f) or {}
            config.setdefault('processing-config', {})['learned'] = self.learned
            with open(path, "w", encoding="utf-8") as f:
                yaml.dump(config, f, allow_unicode=True)
        except (OSError, yaml.YAMLError) as e:
            self.log(i18n.tr("Не удалось сохранить выученные параметры скана: {err}", err=e))

    # === Редактор области интереса (канва кадра) ===

    @property
    def canvas_width(self):
        w = self.canvas.winfo_width()
        return w if w > 1 else 480

    def on_click(self, event):
        if getattr(self, '_roi_locked', False):
            return
        self.canvas.focus_set()
        if getattr(self, 'drawing_zone', False):
            # клик рядом с первой точкой замыкает зону (как двойной клик)
            if len(self.zone_points) >= 3:
                fx, fy = self.zone_points[0]
                if abs(event.x - fx) <= ZONE_CLOSE_PX and abs(event.y - fy) <= ZONE_CLOSE_PX:
                    self._finish_entry_zone()
                    return
            self.zone_points.append((event.x, event.y))
            self._draw_zone_points(self.zone_points, closed=False)
            return
        if self.roi_mode == "rectangle":
            self.start_x = event.x
            self.start_y = event.y
            self.dragging = True
        elif self.roi_mode == "polygon":
            if not self.drawing_polygon:
                # Начинаем рисовать новый многоугольник
                self.roi_points = []
                self.drawing_polygon = True
                self.canvas.delete("roi_polygon")
                self.canvas.delete("roi_points")
            
            # Добавляем точку
            self.roi_points.append((event.x, event.y))
            
            # Рисуем точку
            self.canvas.create_oval(event.x-3, event.y-3, event.x+3, event.y+3, 
                                  fill="red", tags="roi_points")
            
            # Рисуем линии между точками
            if len(self.roi_points) > 1:
                prev_point = self.roi_points[-2]
                self.canvas.create_line(prev_point[0], prev_point[1], event.x, event.y, 
                                      fill="red", width=2, tags="roi_polygon")

    def on_drag(self, event):
        if getattr(self, '_roi_locked', False):
            return
        if self.dragging and self.roi_mode == "rectangle":
            self.end_x = event.x
            self.end_y = event.y
            self.canvas.delete("roi_rectangle")
            self.canvas.create_rectangle(self.start_x, self.start_y, self.end_x, self.end_y, outline="red", tags="roi_rectangle")

    def on_release(self, event):
        if getattr(self, '_roi_locked', False):
            return
        if self.dragging and self.roi_mode == "rectangle":
            self.dragging = False
            self.end_x = event.x
            self.end_y = event.y
            if self.end_x == self.start_x or self.end_y == self.start_y:
                # клик без протягивания: нулевая площадь - не область,
                # прежняя ROI остаётся (перерисовываем: on_drag мог её стереть)
                self.canvas.delete("roi_rectangle")
                if self.roi and len(self.roi) == 4 \
                        and all(isinstance(v, (int, float)) for v in self.roi):
                    x1, y1, x2, y2 = self.roi
                    self.canvas.create_rectangle(
                        *self._pct_to_canvas_pt(x1, y1),
                        *self._pct_to_canvas_pt(x2, y2),
                        outline="red", tags="roi_rectangle")
                return
            self.roi = normalize_rect(
                (*self._canvas_pt_to_pct(self.start_x, self.start_y),
                 *self._canvas_pt_to_pct(self.end_x, self.end_y)))
            self.canvas.create_rectangle(self.start_x, self.start_y, self.end_x, self.end_y, outline="red", tags="roi_rectangle")

    def _roi_undo_point(self, event=None):
        """Backspace: убрать последнюю точку рисуемого многоугольника"""
        if getattr(self, '_roi_locked', False):
            return "break"
        if getattr(self, 'drawing_zone', False):
            if self.zone_points:
                self.zone_points.pop()
                self._draw_zone_points(self.zone_points, closed=False)
            return "break"
        if self.roi_mode != "polygon" or not self.drawing_polygon \
                or not self.roi_points:
            return "break"
        self.roi_points.pop()
        self.canvas.delete("roi_points")
        self.canvas.delete("roi_polygon")
        for x, y in self.roi_points:
            self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3,
                                    fill="red", tags="roi_points")
        for i in range(1, len(self.roi_points)):
            p1, p2 = self.roi_points[i - 1], self.roi_points[i]
            self.canvas.create_line(p1[0], p1[1], p2[0], p2[1],
                                    fill="red", width=2, tags="roi_polygon")
        if not self.roi_points:
            self.drawing_polygon = False
        return "break"

    def finish_polygon(self, event):
        """Завершает рисование многоугольника"""
        if getattr(self, '_roi_locked', False):
            return
        if getattr(self, 'drawing_zone', False):
            self._finish_entry_zone()
            return
        if self.roi_mode == "polygon" and self.drawing_polygon and len(self.roi_points) >= 3:
            # Замыкаем многоугольник
            if len(self.roi_points) > 2:
                first_point = self.roi_points[0]
                last_point = self.roi_points[-1]
                self.canvas.create_line(last_point[0], last_point[1], first_point[0], first_point[1], 
                                      fill="red", width=2, tags="roi_polygon")
            
            # Сохраняем ROI в процентах
            self.roi = [list(self._canvas_pt_to_pct(x, y)) for x, y in self.roi_points]
            self.drawing_polygon = False
            self.log(i18n.tr("Многоугольная ROI создана с {n} точками", n=len(self.roi_points)))

    def clear_roi(self):
        """Очищает текущую ROI"""
        self.canvas.delete("roi_rectangle")
        self.canvas.delete("roi_polygon")
        self.canvas.delete("roi_points")
        self.roi = None
        self.roi_points = []
        self.drawing_polygon = False
        self.dragging = False

    # --- зона входа: второй контур внутри ROI ---

    ZONE_COLOR = "#33dd33"

    def start_entry_zone(self):
        """Кнопка «Зона входа»: следующие клики по канве - точки зоны."""
        if getattr(self, '_roi_locked', False):
            return
        self.drawing_polygon = False
        self.dragging = False
        self.drawing_zone = True
        self.zone_points = []
        self.canvas.delete("zone_polygon")
        self.canvas.delete("zone_points")
        self.canvas.focus_set()
        self.log(i18n.tr("Зона входа: кликайте точки вокруг бочки, двойной клик - завершить"))

    def _finish_entry_zone(self):
        """Замыкает рисуемую зону (от 3 точек) и запоминает её в процентах."""
        if len(self.zone_points) < 3:
            return False
        self.entry_zone = [list(self._canvas_pt_to_pct(x, y)) for x, y in self.zone_points]
        self.drawing_zone = False
        self._draw_entry_zone()
        self.log(i18n.tr("Зона входа создана с {n} точками", n=len(self.zone_points)))
        return True

    def commit_pending_zone(self):
        """Перед запуском прогона/скана: недорисованная зона (точки
        накликаны, но не замкнута двойным кликом) не теряется молча - от 3
        точек замыкается, иначе рисование отменяется и на канве снова
        сохранённая зона."""
        if not getattr(self, 'drawing_zone', False):
            return
        if not self._finish_entry_zone():
            self.drawing_zone = False
            self.zone_points = []
            self._draw_zone_points([], closed=False)
            self._draw_entry_zone()
            self.log(i18n.tr("Зона входа не дорисована (меньше 3 точек) - оставлена прежняя"))

    def clear_entry_zone(self):
        """Кнопка «Сбросить зону»: зоной входа становится вся ROI."""
        if getattr(self, '_roi_locked', False):
            return
        self.canvas.delete("zone_polygon")
        self.canvas.delete("zone_points")
        self.entry_zone = None
        self.zone_points = []
        self.drawing_zone = False

    def _draw_zone_points(self, points, closed):
        """Контур зоны входа по точкам канвы (зелёный, поверх ROI)."""
        self.canvas.delete("zone_polygon")
        self.canvas.delete("zone_points")
        for x, y in points:
            self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3,
                                    fill=self.ZONE_COLOR, tags="zone_points")
        n = len(points)
        for i in range(n if closed else n - 1):
            p1, p2 = points[i], points[(i + 1) % n]
            self.canvas.create_line(p1[0], p1[1], p2[0], p2[1], fill=self.ZONE_COLOR,
                                    width=2, dash=(6, 3), tags="zone_polygon")

    def _draw_entry_zone(self):
        """Сохранённая зона входа (проценты кадра) на канве."""
        zone = getattr(self, 'entry_zone', None)
        if zone:
            self._draw_zone_points([self._pct_to_canvas_pt(x, y) for x, y in zone],
                                   closed=True)

    def switch_roi_mode(self, mode):
        """Переключает режим ROI между прямоугольником и многоугольником"""
        self.roi_mode = mode
        self.clear_roi()
        self.label_roi.config(text=i18n.tr("Выберите прямоугольную область интереса:")
                              if mode == "rectangle" else "")

    def display_image(self, image):
        """Кадр (PIL) на канве ROI-редактора: вписан с сохранением пропорций
        (горизонталь/вертикаль/4K - без растяжения), по центру. Прямоугольник
        кадра на канве запоминается: проценты ROI считаются от кадра."""
        # очистка обязательна: иначе новое изображение ляжет поверх старого
        # вместе с ROI-фигурами прошлой папки (переключение дней)
        self.canvas.delete("all")
        cw, ch = self.canvas_width, CANVAS_HEIGHT
        k = min(cw / image.width, ch / image.height)
        w, h = max(1, round(image.width * k)), max(1, round(image.height * k))
        image = image.convert('RGB').resize((w, h), Image.Resampling.LANCZOS)
        x0, y0 = (cw - w) // 2, (ch - h) // 2
        self._canvas_img_rect = (x0, y0, w, h)
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.create_image(x0, y0, image=self.photo, anchor=tk.NW)
        self.canvas.image = self.photo

    def _canvas_rect(self):
        """(x0, y0, w, h) кадра на канве ROI; до первого кадра - вся канва."""
        return getattr(self, '_canvas_img_rect', None) or \
            (0, 0, self.canvas_width, CANVAS_HEIGHT)

    def _canvas_pt_to_pct(self, x, y):
        """Точка канвы -> проценты кадра (клэмп в 0..100: клик по полям)."""
        x0, y0, w, h = self._canvas_rect()
        return (min(100.0, max(0.0, 100 * (x - x0) / w)),
                min(100.0, max(0.0, 100 * (y - y0) / h)))

    def _pct_to_canvas_pt(self, px, py):
        """Проценты кадра -> точка канвы."""
        x0, y0, w, h = self._canvas_rect()
        return x0 + px * w / 100, y0 + py * h / 100

    def show_canvas_with_roi(self, canvas_path):
        """Показывает изображение canvas и сохранённый ROI поверх него"""
        if not os.path.exists(canvas_path):
            return False
        try:
            with Image.open(canvas_path) as image:
                image.load()
                self.display_image(image)
        except Exception as e:
            self.log(i18n.tr("Ошибка отображения canvas: {err}", err=e))
            return False
        # Если есть сохраненный ROI, показываем его
        if self.roi:
            if self.roi_mode == "rectangle":
                x1, y1, x2, y2 = self.roi
                self.canvas.create_rectangle(
                    *self._pct_to_canvas_pt(x1, y1),
                    *self._pct_to_canvas_pt(x2, y2),
                    outline="red",
                    tags="roi_rectangle"
                )
            elif self.roi_mode == "polygon":
                # Конвертируем точки из процентов в пиксели
                pixel_points = [self._pct_to_canvas_pt(x, y) for x, y in self.roi]

                # Рисуем точки
                for x, y in pixel_points:
                    self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="red", tags="roi_points")

                # Рисуем линии многоугольника
                for i in range(len(pixel_points)):
                    p1 = pixel_points[i]
                    p2 = pixel_points[(i + 1) % len(pixel_points)]
                    self.canvas.create_line(p1[0], p1[1], p2[0], p2[1],
                                            fill="red", width=2, tags="roi_polygon")
        self._draw_entry_zone()
        return True

    def refresh_canvas_from_folder(self):
        """Показывает canvas.jpg текущей рабочей папки с сохранённым ROI"""
        canvas_path = os.path.join(self.output_folder, "canvas.jpg")
        if not os.path.exists(canvas_path):
            # кадра из этой папки ещё нет - не показываем канвас прошлой папки
            self.canvas.delete("all")
            self._canvas_img_rect = None
            return False
        return self.show_canvas_with_roi(canvas_path)

    def create_canvas_from_video(self, video_path):
        if not video_path or not os.path.isfile(video_path):
            # исходника нет на диске - кадр не взять, остаётся canvas.jpg папки
            return
        if os.path.exists(self.output_folder):
            work_folder = self.output_folder
        else:
            work_folder = self._app_folder

        canvas_path = os.path.join(work_folder, "canvas.jpg")
        """Создает canvas.jpg из видео"""
        try:
            # Получаем длительность видео
            cmd = [get_ffprobe_path(),
                   '-v',
                   'error',
                   '-show_entries',
                   'format=duration',
                   '-of',
                   'default=noprint_wrappers=1:nokey=1',
                   video_path]
            duration = float(subprocess.check_output(cmd).decode().strip())

            # Берем кадр из середины видео
            seek_time = duration / 2

            # canvas.jpg: кадр из середины видео в родном разрешении (общий
            # save_still); вписывает в канву с сохранением пропорций UI
            if not save_still(video_path, canvas_path, seek_time):
                print(f"Ошибка создания canvas.jpg (1): {video_path}")
                return None
            # Показываем кадр на канве и сохранённый ROI
            self.show_canvas_with_roi(canvas_path)
            return True
        except Exception as e:
            self.log(i18n.tr("Ошибка создания canvas.jpg (2): {err}", err=e))
            return False

    def _roi_bbox_percentages(self):
        """BBox ROI в процентах (L, T, R, B) из прямоугольника или полигона."""
        if self._is_flat_rectangle(self.roi):
            return tuple(self.roi)
        xs = [p[0] for p in self.roi]
        ys = [p[1] for p in self.roi]
        return (min(xs), min(ys), max(xs), max(ys))

    @staticmethod
    def _is_flat_rectangle(roi):
        """Прямоугольник - 4 скаляра; полигон из 4 точек тоже даёт len==4."""
        return len(roi) == 4 and all(isinstance(v, (int, float)) for v in roi)
