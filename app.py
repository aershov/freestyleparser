import os
# Ultralytics при импорте проверяет интернет (соединение с 1.1.1.1/8.8.8.8),
# а при детекции шлёт анонимную статистику в Google Analytics и умеет
# сам доустанавливать пакеты через pip. Приложению это не нужно: модели
# лежат в бандле, видео обрабатывается локально. YOLO_OFFLINE выключает
# всё это до первого импорта ultralytics (наследуется и воркерами).
os.environ.setdefault('YOLO_OFFLINE', 'True')

import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import datetime
import threading
import logging
from utils import DEFAULT_PROCESSING_PARAMS
from athlete_attribution import AthleteAttribution
import time
import i18n
import ui_tr

ui_tr.install()

from scan_marks import ScanMarksMixin
from day_files import DayFilesMixin
from processing_ui import ProcessingBlocksMixin
from attempts_grid import AttemptsGridMixin
from processing_run import ProcessingRunMixin
from diagnostics import DiagnosticsMixin
from window_ui import WindowUiMixin
from attempt_media import AttemptMediaMixin
from app_settings import SettingsMixin
from app_runtime import APP_VERSION, _acquire_single_instance_lock
from athletes_ui import AthletesMixin
from athletes_ribbon import AthletesRibbonMixin
from athletes_tiles import AthletesTilesMixin
# splitter тянет torch+ultralytics (~1-3с) - импортируем лениво в местах
# использования, чтобы окно появлялось быстрее
import sys
import traceback


THUMB_X = 180  # (не используется: превью хранятся полным кадром, UI масштабирует)
THUMB_Y = 120

logging.basicConfig(level=logging.INFO)


class FreestyleParserApp(DayFilesMixin, ProcessingBlocksMixin, AttemptsGridMixin,
                         ScanMarksMixin, ProcessingRunMixin, DiagnosticsMixin,
                         WindowUiMixin, AttemptMediaMixin, SettingsMixin,
                         AthletesMixin, AthletesRibbonMixin,
                         AthletesTilesMixin):
    APP_VERSION = APP_VERSION  # для DiagnosticsMixin.setup_logger

    def __init__(self, root):
        self.root = root
        # очереди рабочие потоки -> главный поток (лог, вызовы UI): до
        # запуска любых потоков
        self._init_ui_queues()
        self.root.title(i18n.tr("app.title", version=APP_VERSION))
        self.root.geometry("1605x900")

        # Цвет фона кнопок по умолчанию: 'SystemButtonFace' существует только
        # на Windows, на Linux/macOS Tk не знает такого имени цвета,
        # поэтому берём фактическое значение из Tk
        probe_button = tk.Button(root)
        self.button_face_color = probe_button.cget('bg')
        probe_button.destroy()

        # Инициализируем переменные
        current_date = datetime.date.today()
        formatted_date = current_date.strftime("%Y-%m-%d")
        self._app_folder = os.path.expanduser("~/.FreestyleParser")
        if not os.path.exists(self._app_folder):
            os.makedirs(self._app_folder, exist_ok=True)
        # Рабочая папка: последняя использованная, иначе папка текущего дня
        ui_settings = self._load_settings()
        i18n.set_language(ui_settings.get('language', 'ru'), notify=False)
        last_folder = ui_settings.get('last_output_folder')
        if last_folder and os.path.isdir(last_folder):
            self.output_folder = last_folder
        else:
            self.output_folder = os.path.expanduser(f"~/Desktop/FreestyleParser/{formatted_date}")
        self.processing_config_file = os.path.join(self.output_folder, "processing.yaml")
        #TODO почистить это всё (
        self.roi = None  # Теперь это будет список точек многоугольника в процентах
        self.roi_points = []  # Точки многоугольника в пикселях canvas
        self.roi_mode = "polygon"  # "rectangle" или "polygon"
        self.drawing_polygon = False
        self.dragging = False  # протягивание прямоугольника ROI
        # зона входа - многоугольник внутри ROI (сама бочка), в процентах
        self.entry_zone = None
        self.zone_points = []  # точки рисуемой зоны в пикселях canvas
        self.drawing_zone = False
        self.logger = None
        self.selected_files = []
        self.processing = False
        # Раздельные флаги задач: скан и нарезка кандидатов могут идти одновременно
        # (self.processing - общий флаг "идёт работа", сбрасывается кнопкой Остановить)
        self.scan_running = False
        self.cut_running = False
        self._candidates_lock = threading.RLock()
        self._ratings_lock = threading.Lock()
        self.need_update_attempts = False
        self._thumb_model = None   # кеш YOLO для умных превью
        self._embedder = None      # кеш OSNet-эмбеддера для профилей из клипов
        # Атрибутика атлетов: маппинг/assignments/сегменты/банки/реестр -
        # вынесена в athlete_attribution.py, здесь делегирующие свойства
        self.attribution = AthleteAttribution(self)
        self.need_update_segments = False
        self.need_update_files = False
        self.athlete_widgets = []
        self.filter_var = tk.StringVar(value=i18n.tr("Все"))
        self.selected_attempts = set()  # Множество выбранных попыток
        self.selected_segments = set()  # Выбранные сегменты скана (нарезка)
        self.attempt_checkboxes = {}  # Словарь для хранения чекбоксов попыток
        self.attempt_ratings = {}  # Словарь для хранения рейтингов попыток: {attempt: {'up': bool, 'down': bool}}
        self.active_rating_filters = set()  # Множество активных фильтров по рейтингу
        self.processing_params = DEFAULT_PROCESSING_PARAMS.copy()
        self._progress_percent = 0.0
        self.slowmo_var = None  # tk.BooleanVar, создаётся в setup_ui
        self._active_slowmo_factor = 1  # коэффициент замедления текущей обработки
        self._audio_stream_cache = {}  # video_path -> bool (есть ли аудио-дорожка)
        self._file_duration_cache = {}  # video_path -> длительность файла, с
        self.strategy_var = None     # режим обработки (комбобокс, setup_ui)
        self._thumb_photo_cache = {}
        self.candidates = []  # кандидаты попыток ручного режима: {file,start,end,thumbnail,selected,status}
        self.candidate_vars = {}  # ключ кандидата -> tk.BooleanVar чекбокса
        self.candidates_file = None  # путь candidates.yaml, обновляется в on_output_folder_changed
        self._scan_found = 0
        # единая точка продолжения: режим текущего прогона и номер последней
        # закоммиченной попытки (пишутся в processing_state.yaml)
        self._run_mode = None
        self._run_last_number = 0

        # self.on_output_folder_changed()

        # Создаем интерфейс
        self.setup_ui()
        self._start_ui_pump()
        self._setup_window_icon()
        if os.path.exists(self.output_folder):
            self.on_output_folder_changed()
        else:
            # Папки нет - явно показываем это в интерфейсе
            self.update_folder_status()
            print(f"Рабочая папка не существует: {self.output_folder} - "
                  f"выберите день (📅) или папку (Изменить)")
        # «Обработать»/«Продолжить» - по точке продолжения текущей папки
        self.update_process_button_state()
        # блок обработки живой, только если есть исходники на диске
        self._apply_sources_state()
        # Запускаем периодическое обновление
        self.root.after(1000, self.periodic_update)
        # после отрисовки окна: пересчитать колонки сетки попыток
        # по реальной ширине (до маппинга winfo_width() == 1)
        self.root.after_idle(self._maybe_relayout_attempts)

    def _setup_window_icon(self):
        """Иконка окна: icon.ico рядом с app.py (в exe - из распакованного бандла)"""
        icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'icon.ico')
        try:
            if os.path.exists(icon_path):
                self._icon_image = ImageTk.PhotoImage(Image.open(icon_path))
                self.root.iconphoto(True, self._icon_image)
        except Exception as e:
            print(f"Не удалось установить иконку окна: {e}")

    def periodic_update(self):
        """Периодическое обновление интерфейса (таймер живёт даже при
        ошибке отрисовки - иначе панель попыток замирает до перезапуска)"""
        try:
            # детект выхода из сна: тик раз в секунду, большой скачок
            # времени означает, что машина спала (обработка прервана)
            now = time.time()
            last = getattr(self, '_last_tick_t', None)
            self._last_tick_t = now
            if last is not None and now - last > 30:
                self.log(i18n.tr("Компьютер выходил из спящего режима. "
                                 "Если обработка остановилась - запустите её "
                                 "снова: уже обработанные файлы пропускаются, "
                                 "доделается только остаток."), logging.WARNING)
            if self.need_update_attempts:
                self.update_attempt_thumbnails()
                self.need_update_attempts = False
            if self.need_update_segments:
                self.need_update_segments = False
                self.update_segments_panel()
            if self.need_update_files:
                self.need_update_files = False
                self._render_file_list()
            self._poll_sources()
            self._sync_progress_area()
            if self.processing:
                self.progress_var.set(min(self._progress_percent, 100.0))
                self._update_progress_info()
        except Exception:
            self.log(i18n.tr("Ошибка обновления интерфейса: {err}", err=traceback.format_exc()),
                     logging.ERROR)
        self.root.after(1000, self.periodic_update)

    # === Режим 'Попытки (атриб.)': сплиттер попыток + автоатрибуция ===
    # Логика атрибутики - в athlete_attribution.AthleteAttribution;
    # ниже - делегирующие свойства и обёртки с прежними именами (UI не меняется)

    def get_relative_path(self, path):
        """Преобразует абсолютный путь в относительный относительно output_folder"""
        if not os.path.isabs(path):
            return path
        try:
            return os.path.relpath(path, self.output_folder)
        except ValueError:
            return path

    def get_absolute_path(self, path):
        """Преобразует относительный путь в абсолютный относительно output_folder"""
        if os.path.isabs(path):
            return path
        return os.path.join(self.output_folder, path)

    def setup_ui(self):
        """Окно целиком: раскладка панелей, переключатель языка, панель
        «Атлеты / Скан», логи, оформление панелей, колесо мыши."""
        self._build_main_layout()
        self._build_athletes_panel()
        self._build_log_panel()
        self._decorate_panels()

        # колесо мыши: один глобальный обработчик для всех скроллируемых панелей
        self._setup_wheel_scrolling()

        # Плавающий выбор языка: поднимаем поверх всего (панели созданы
        # позже него и по z-порядку лежат выше)
        self.header_bar.lift()

    def _build_main_layout(self):
        """Основной контейнер, переключатель языка, левый блок (файлы, ROI,
        настройки обработки) и правый блок с панелью «Попытки»."""
        # === Основной контейнер с вертикальной ориентацией ===
        self.main_frame = tk.PanedWindow(self.root, orient=tk.VERTICAL)
        # заметный шов: иначе на Windows границу панелей не видно и
        # не за что ухватиться мышью (ресайз кажется сломанным)
        # отступ снизу 34px - полоса под язычок «Логи» (иначе на низком
        # окне он накрывает кнопку «Обработать»)
        self.main_frame.configure(sashwidth=6, sashrelief=tk.RAISED)
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(10, 34))

        self._build_language_switch()

        # === Верхний контейнер с двумя частями ===
        self.top_frame = tk.PanedWindow(self.main_frame, orient=tk.HORIZONTAL)
        self.main_frame.add(self.top_frame)

        # === ЛЕВЫЙ БЛОК (скроллируемый: на небольших экранах не влезает) ===
        self.left_frame = tk.Frame(self.top_frame, width=495)
        self.top_frame.add(self.left_frame, width=495, minsize=495)

        self.left_canvas = tk.Canvas(self.left_frame, highlightthickness=0)
        left_scroll = ttk.Scrollbar(self.left_frame, orient=tk.VERTICAL,
                                    command=self.left_canvas.yview)
        self.left_canvas.configure(yscrollcommand=left_scroll.set)
        left_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.left_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.left_inner = tk.Frame(self.left_canvas)
        self._left_win = self.left_canvas.create_window(
            (0, 0), window=self.left_inner, anchor='nw')
        self.left_inner.bind(
            '<Configure>',
            lambda e: self.left_canvas.configure(
                scrollregion=self.left_canvas.bbox('all')))
        self.left_canvas.bind(
            '<Configure>',
            lambda e: self.left_canvas.itemconfigure(self._left_win, width=e.width))

        # --- Выбор файлов ---
        self._build_files_block()

        # --- Область интереса ---
        self._build_roi_block()

        # --- Настройки обработки ---
        self._build_processing_block()


        # === ПРАВЫЙ БЛОК ===
        self.right_frame = tk.PanedWindow(self.top_frame, orient=tk.HORIZONTAL)
        self.top_frame.add(self.right_frame)

        # --- Попытки ---
        self._build_attempts_panel()

if __name__ == "__main__":
    lock_sock = _acquire_single_instance_lock()
    if lock_sock is None:
        root = tk.Tk()
        root.withdraw()
        messagebox.showwarning(
            "Freestyle Parser",
            i18n.tr("Программа уже запущена.\n"
                    "Если окна не видно - подождите пару секунд при первом запуске "
                    "или проверьте панель задач."))
        sys.exit(0)
    try:
        root = tk.Tk()
        app = FreestyleParserApp(root)
        root.mainloop()
    except Exception as e:
        messagebox.showerror(i18n.tr("Ошибка запуска"),
                             i18n.tr("Не удалось запустить приложение:\n{err}", err=str(e)))
