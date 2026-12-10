import os
# Ultralytics при импорте проверяет интернет (соединение с 1.1.1.1/8.8.8.8),
# а при детекции шлёт анонимную статистику в Google Analytics и умеет
# сам доустанавливать пакеты через pip. Приложению это не нужно: модели
# лежат в бандле, видео обрабатывается локально. YOLO_OFFLINE выключает
# всё это до первого импорта ultralytics (наследуется и воркерами).
os.environ.setdefault('YOLO_OFFLINE', 'True')

import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
import cv2
from PIL import Image, ImageTk
import subprocess
import datetime
import threading
import yaml
import logging
from utils import *
from athlete_attribution import AthleteAttribution
import time
import i18n
import ui_tr

ui_tr.install()

from Components import AthleteWidget
from scan_marks import ScanMarksMixin
from day_files import DayFilesMixin
from processing_ui import ProcessingBlocksMixin
from attempts_grid import AttemptsGridMixin
from processing_run import ProcessingRunMixin
from diagnostics import DiagnosticsMixin
# splitter тянет torch+ultralytics (~1-3с) - импортируем лениво в местах
# использования, чтобы окно появлялось быстрее
import sys
import pathlib
import traceback

def _git_version(base):
    """Последний git-тег (как build.py) - для запуска из исходников, где
    version.txt остаётся от прошлой сборки и устаревает. Молча None,
    если git нет / не репозиторий / долго."""
    try:
        kwargs = {}
        if sys.platform == 'win32':
            kwargs['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        out = subprocess.run(['git', 'describe', '--tags', '--abbrev=0'],
                             cwd=base, capture_output=True, timeout=3, **kwargs)
        v = out.stdout.decode('utf-8', 'replace').strip().lstrip('v')
        return v if out.returncode == 0 and v else None
    except Exception:
        return None


def _load_app_version():
    """Версия из version.txt, который build.py пишет из git-тега при сборке
    (в бандле). Из исходников - сначала последний git-тег, version.txt -
    запасной вариант. Fallback - 'dev'."""
    base = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
    if not getattr(sys, 'frozen', False):
        v = _git_version(base)
        if v:
            return v
    try:
        with open(os.path.join(base, 'version.txt')) as f:
            v = f.read().strip()
            if v:
                return v
    except Exception:
        pass
    return 'dev'


APP_VERSION = _load_app_version()

THUMB_X = 180  # (не используется: превью хранятся полным кадром, UI масштабирует)
THUMB_Y = 120

logging.basicConfig(level=logging.INFO)


class FreestyleParserApp(DayFilesMixin, ProcessingBlocksMixin, AttemptsGridMixin,
                         ScanMarksMixin, ProcessingRunMixin, DiagnosticsMixin):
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
            if self.processing:
                self.progress_var.set(min(self._progress_percent, 100.0))
                self._update_progress_info()
        except Exception:
            self.log(i18n.tr("Ошибка обновления интерфейса: {err}", err=traceback.format_exc()),
                     logging.ERROR)
        self.root.after(1000, self.periodic_update)

    def on_attempt_drag_end(self, event, attempt):
        """Обработчик окончания перетаскивания попытки"""
        # Отменяем таймер перетаскивания
        if hasattr(self, 'drag_timer'):
            self.root.after_cancel(self.drag_timer)
            delattr(self, 'drag_timer')

        # Удаляем окно перетаскивания
        if hasattr(self, 'drag_window'):
            self.drag_window.destroy()
            delattr(self, 'drag_window')

        # Получаем координаты курсора
        x = event.x_root
        y = event.y_root

        # Проверяем, находится ли курсор над кнопкой "+ Новый атлет"
        button_x = self.button_add_athlete.winfo_rootx()
        button_y = self.button_add_athlete.winfo_rooty()
        button_width = self.button_add_athlete.winfo_width()
        button_height = self.button_add_athlete.winfo_height()

        if (button_x <= x <= button_x + button_width and
                button_y <= y <= button_y + button_height):
            # Если курсор над кнопкой "+ Новый атлет", отвязываем попытку
            self.assign_attempt_to_athlete(attempt, None)
            self.log(i18n.tr("Попытка {attempt} отвязана от атлета", attempt=attempt))
            return

        # Проверяем, находится ли курсор над виджетом атлета
        for athlete_widget in self.athlete_widgets:
            # Получаем координаты виджета атлета
            athlete_x = athlete_widget.winfo_rootx()
            athlete_y = athlete_widget.winfo_rooty()
            athlete_width = athlete_widget.winfo_width()
            athlete_height = athlete_widget.winfo_height()

            # Проверяем, находится ли курсор над виджетом атлета
            if (athlete_x <= x <= athlete_x + athlete_width and
                    athlete_y <= y <= athlete_y + athlete_height):
                # Получаем имя атлета
                athlete_name = athlete_widget.name

                # Обновляем маппинг
                self.assign_attempt_to_athlete(attempt, athlete_name)
                self.log(i18n.tr("Попытка {attempt} привязана к атлету {athlete_name}",
                                 attempt=attempt, athlete_name=athlete_name))
                return

    def _settings_file(self):
        return os.path.join(self._app_folder, "settings.yaml")

    def _on_language_selected(self, event=None):
        """Смена языка из шапки: применяем и запоминаем в настройках."""
        code = self._lang_by_code.get(self.lang_var.get())
        if code:
            self._apply_language(code)

    def _apply_language(self, code):
        i18n.set_language(code)
        ui = self.settings.setdefault('ui', {})
        ui['language'] = code
        self._save_settings()
        self.root.title(i18n.tr("app.title", version=APP_VERSION))
        # Рантайм-перерисовка всех запомненных виджетов и открытых окон
        ui_tr.retext(self.root)
        self.lang_var.set(code.upper())

    def _load_settings(self):
        """Настройки из ~/.FreestyleParser/settings.yaml (старый плоский формат
        с last_output_folder мигрируем)."""
        try:
            f = self._settings_file()
            if os.path.exists(f):
                with open(f, "r", encoding="utf-8") as fh:
                    data = yaml.safe_load(fh) or {}
                ui = data.get('ui') or {}
                self.settings = {'ui': ui}
                last = data.get('last_output_folder')
                if last:
                    ui.setdefault('last_output_folder', last)
                return ui
        except Exception:
            pass
        self.settings = {'ui': {}}
        return self.settings['ui']

    def _save_settings(self):
        """Сохраняет настройки (ui.*)."""
        try:
            with open(self._settings_file(), "w", encoding="utf-8") as f:
                yaml.dump({'ui': self.settings.get('ui', {})}, f,
                          allow_unicode=True)
        except Exception as e:
            print(f"Не удалось сохранить настройки: {e}")

    def get_colors_from_athlete(self, frame_bg, frame_with, bbox=None, k=5, threshold=10):
        roi = extract_athlete_difference(frame_bg, frame_with, bbox)
        if roi is None:
            return []

        # --- Фильтруем пустые/неподходящие регионы ---
        non_zero_pixels = cv2.countNonZero(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
        total_pixels = roi.shape[0] * roi.shape[1]
        if total_pixels == 0 or non_zero_pixels / total_pixels < 0.05:
            print("[INFO] ROI слишком мал или пуст")
            return []

        # --- Анализируем цвета только в этой области ---
        dominant_colors = get_dominant_colors(roi, k, threshold)

        return dominant_colors


    # === Режим 'Попытки (атриб.)': сплиттер попыток + автоатрибуция ===
    # Логика атрибутики - в athlete_attribution.AthleteAttribution;
    # ниже - делегирующие свойства и обёртки с прежними именами (UI не меняется)

    @property
    def athlete_mapping(self):
        return self.attribution.athlete_mapping

    @athlete_mapping.setter
    def athlete_mapping(self, value):
        self.attribution.athlete_mapping = value

    @property
    def attempt_assignments(self):
        return self.attribution.attempt_assignments

    @attempt_assignments.setter
    def attempt_assignments(self, value):
        self.attribution.attempt_assignments = value

    @property
    def athlete_segments(self):
        return self.attribution.athlete_segments

    @athlete_segments.setter
    def athlete_segments(self, value):
        self.attribution.athlete_segments = value

    @property
    def _segment_profiles(self):
        return self.attribution.segment_profiles

    @_segment_profiles.setter
    def _segment_profiles(self, value):
        self.attribution.segment_profiles = value


    def _load_profile_store(self):
        """Профили попыток дня: {basename: {'vest': vec, 'boat': vec}}."""
        return self.attribution.load_profile_store()
    def _save_profile_store(self, store):
        self.attribution.save_profile_store(store)
    def _registry_file(self):
        return self.attribution.registry_file()
    def _load_registry(self):
        """Реестр: {имя: {'vest': [векторы 1664], 'boat': [векторы 18]}}.
        Кешируется; пополняется подтверждениями попыток и сегментов."""
        return self.attribution.load_registry()
    def _save_registry(self, reg):
        self.attribution.save_registry(reg)
    def _registry_add_sample(self, name, vest, boat):
        """Добавляет профиль подтверждённой попытки/сегмента в реестр."""
        self.attribution.registry_add_sample(name, vest, boat)
    def _registry_banks(self):
        """Банки из реестра: СЫРЫЕ сэмплы по атлетам (списки векторов).
        Усреднение не делаем: сэмплы разных скинов (лето/зима, куртки)
        в среднем не совпадут ни с чем - сравнение идёт max по сэмплам."""
        return self.attribution.registry_banks()
    def _segments_file(self):
        return self.attribution.segments_file()
    def _segment_store_file(self):
        return self.attribution.segment_store_file()
    def _load_segments(self):
        self.attribution.load_segments()
    def _save_segments(self):
        self.attribution.save_segments()
    def _save_segment_profiles(self):
        self.attribution.save_segment_profiles()
    def _base_banks(self):
        """Базовые банки ~/.FreestyleParser/banks/*.npz (read-only, формат
        как у registry.npz: names/vest/boat, строки-сэмплы). Возвращаем
        СЫРЫЕ сэмплы списками - сравнение max по сэмплам (скины/сезоны).
        Кешируется на сессию (банки read-only); вызывается на каждую плитку."""
        return self.attribution.base_banks()
    def _athlete_banks(self, store):
        """Банки атлетов по приоритету: подтверждённый маппинг папки >
        личный реестр > базовые банки. Локальные затирают базовые
        при совпадении имён."""
        return self.attribution.athlete_banks(store)
    def _attempt_athlete_sim(self, profile, bank):
        """Похожесть попытки и банка: MAX по сэмплам банка (скины, сезоны,
        ракурсы). Сэмпл = OSNet+жилет косинус + совпадение бина лодки."""
        return self.attribution.attempt_athlete_sim(profile, bank)

    def _try_auto_assign(self, store, name, banks):
        """Уверенное авто-присвоение одной попытки (под lock вызывающего).
        True - присвоена (провизорная привязка сохранена сразу)."""
        return self.attribution.try_auto_assign(store, name, banks)
    def _auto_assign_attempts(self, store, banks):
        """Автоприсвоение новых попыток: уверенные - в provизорные привязки
        (assignments.yaml, до подтверждения пользователем), спорные - в лог.
        Банки строятся только из подтверждённого маппинга, поэтому ошибка
        авто-привязки не отравляет дальнейшую атрибуцию.
        Вызывается в конце прогона и после каждого подтверждения."""
        self.attribution.auto_assign_attempts(store, banks)
    def refresh_auto_assignments(self, store=None):
        """Пересобирает банки (по подтверждённому маппингу) и немедленно
        перепредлагает авто-привязки - подтверждение учитывается сразу.
        store=None -> загрузить с диска; иначе используется живой store
        (вызов из on_attempt_found в рабочем потоке)."""
        self.attribution.refresh_auto_assignments(store=store)

    def confirm_segment(self, seg, athlete_name=None):
        """Подтверждение сегмента скана: атлет фиксируется, профиль сегмента
        пополняет глобальный реестр."""
        athlete = athlete_name or seg.get('athlete')
        if not athlete:
            return
        seg['athlete'] = athlete
        seg['confirmed'] = True
        prof = self._segment_profiles.get(seg.get('key'))
        if prof is not None:
            self._registry_add_sample(athlete, prof['vest'], prof['boat'])
            self.log(i18n.tr("Сегмент подтверждён: {athlete} — {start:.1f}–"
                             "{end:.1f}с ({file}) - банк пополнен",
                             athlete=athlete, start=seg['start'],
                             end=seg['end'], file=seg['file']))
        else:
            self.log(i18n.tr("Сегмент подтверждён: {athlete} ({file})",
                             athlete=athlete, file=seg['file']))
        self._save_segments()
        self.update_segments_panel()
        self.need_update_attempts = True  # плитки сегментов в основной сетке
        self.update_athlete_list()

    def remove_segment_assignment(self, seg):
        """Снимает привязку сегмента (в т.ч. подтверждение)."""
        seg['athlete'] = None
        seg['sim'] = None
        seg['confirmed'] = False
        self._save_segments()
        self.update_segments_panel()
        self.need_update_attempts = True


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

    def load_athlete_mapping(self):
        """Загружает маппинг атлетов из файла"""
        self.attribution.load_athlete_mapping()

    def _prune_athlete_mapping(self):
        """Убирает из маппинга привязки к несуществующим файлам.
        Пустые атлеты не удаляются (атлет мог быть только что создан)."""
        return self.attribution.prune_athlete_mapping()
    def _load_assignments(self):
        """Загружает авто-привязки (провизорные, до подтверждения пользователем)."""
        self.attribution.load_assignments()
    def _save_assignments(self):
        self.attribution.save_assignments()
    def confirm_assignment(self, attempt, athlete_name=None):
        """Подтверждает привязку попытки (auto -> confirmed в mapping.yaml)."""
        a = self.attempt_assignments.get(attempt)
        athlete = athlete_name or (a or {}).get('athlete')
        if not athlete:
            return
        self.attempt_assignments.pop(attempt, None)
        if athlete not in self.athlete_mapping:
            self.athlete_mapping[athlete] = []
        if attempt not in self.athlete_mapping[athlete]:
            self.athlete_mapping[athlete].append(attempt)
        self._save_assignments()
        self.save_athlete_mapping()
        # профиль попытки - в глобальный реестр (банк живёт между папками)
        prof = self._load_profile_store().get(attempt)
        if prof is not None:
            self._registry_add_sample(athlete, prof['vest'], prof['boat'])
        self.log(i18n.tr("Подтверждено: {attempt} → {athlete}", attempt=attempt, athlete=athlete))
        self._refresh_attempt_tile(attempt)
        self.update_athlete_list()
        self.refresh_auto_assignments()

    def remove_assignment(self, attempt):
        """Снимает любую привязку попытки (и авто, и подтверждённую)."""
        changed = self.attempt_assignments.pop(attempt, None) is not None
        for attempts in self.athlete_mapping.values():
            if attempt in attempts:
                attempts.remove(attempt)
                changed = True
        if changed:
            self._save_assignments()
            self.save_athlete_mapping()
            self.log(i18n.tr("Привязка снята: {attempt}", attempt=attempt))
            self._refresh_attempt_tile(attempt)
            self.update_athlete_list()
            self.refresh_auto_assignments()

    def confirm_all_auto_assignments(self):
        """Подтверждает авто-привязки одним кликом. При активном фильтре -
        только видимые попытки, скрытые остаются провизорными."""
        if not self.attempt_assignments:
            messagebox.showinfo(i18n.tr("Информация"), i18n.tr("Нет авто-привязок для подтверждения."))
            return
        visible = {os.path.basename(f) for f in self.get_filtered_attempts()}
        n = 0
        touched = []
        for attempt, a in list(self.attempt_assignments.items()):
            if attempt not in visible:
                continue
            athlete = a.get('athlete')
            if not athlete:
                continue
            self.attempt_assignments.pop(attempt, None)
            if athlete not in self.athlete_mapping:
                self.athlete_mapping[athlete] = []
            if attempt not in self.athlete_mapping[athlete]:
                self.athlete_mapping[athlete].append(attempt)
            touched.append(attempt)
            n += 1
        self._save_assignments()
        self.save_athlete_mapping()
        self.log(i18n.tr("Подтверждено авто-привязок: {n}", n=n))
        for attempt in touched:
            self._refresh_attempt_tile(attempt)
        self.update_athlete_list()
        self.refresh_auto_assignments()

    def save_athlete_mapping(self):
        self.attribution.save_athlete_mapping()
    def add_athlete(self):
        """Добавляет нового атлета (с подсказками из банков)"""
        name = self._ask_athlete(self.root)
        if name:
            # Создаем виджет атлета
            athlete_widget = AthleteWidget(self.athletes_container, name, self)
            athlete_widget.pack(fill=tk.X, pady=2)
            self.athlete_widgets.append(athlete_widget)

            # Обновляем маппинг
            if name not in self.athlete_mapping:
                self.athlete_mapping[name] = []
            self.save_athlete_mapping()

            self.log(i18n.tr("Добавлен новый атлет: {name}", name=name))

    def assign_attempt_to_athlete(self, filename, athlete_name):
        """Привязывает попытку к атлету (ручное действие = подтверждённая)."""
        # Ручная привязка снимает провизорную
        if self.attempt_assignments.pop(filename, None) is not None:
            self._save_assignments()

        # Удаляем попытку из всех атлетов
        for attempts in self.athlete_mapping.values():
            if filename in attempts:
                attempts.remove(filename)

        # Если указан атлет, добавляем попытку к нему
        if athlete_name:
            if athlete_name not in self.athlete_mapping:
                self.athlete_mapping[athlete_name] = []
            if filename not in self.athlete_mapping[athlete_name]:
                self.athlete_mapping[athlete_name].append(filename)

        # Сохраняем изменения
        self.save_athlete_mapping()

        # Обновляем отображение
        self._refresh_attempt_tile(filename)
        self.update_athlete_list()
        self.refresh_auto_assignments()

    def update_athlete_list(self):
        """Обновляет список атлетов"""
        # Очищаем контейнер
        for widget in self.athlete_widgets:
            widget.destroy()
        self.athlete_widgets.clear()

        # Добавляем виджеты атлетов
        for name in sorted(self.athlete_mapping.keys()):
            athlete_widget = AthleteWidget(self.athletes_container, name, self)
            athlete_widget.pack(fill=tk.X, pady=2)
            self.athlete_widgets.append(athlete_widget)

            # Устанавливаем состояние выбора
            athlete_widget.set_selected(name == self.filter_var.get())

            # Привязываем обработчик клика
            athlete_widget.button.configure(command=lambda n=name: self.set_filter(n))

    def setup_ui(self):
        # === Основной контейнер с вертикальной ориентацией ===
        self.main_frame = tk.PanedWindow(self.root, orient=tk.VERTICAL)
        # заметный шов: иначе на Windows границу панелей не видно и
        # не за что ухватиться мышью (ресайз кажется сломанным)
        # отступ снизу 34px - полоса под язычок «Логи» (иначе на низком
        # окне он накрывает кнопку «Обработать»)
        self.main_frame.configure(sashwidth=6, sashrelief=tk.RAISED)
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(10, 34))

        # === Плавающий выбор языка в правом верхнем углу (в титлбар ОС
        # Tkinter виджеты не помещает) - поверх пустого угла панели «Попытки» ===
        # Компактно: двухбуквенный код (RU/EN) вместо полного названия
        self.header_bar = tk.Frame(self.main_frame)
        self.header_bar.place(relx=1.0, rely=0.0, x=-12, y=4, anchor='ne')
        self.header_lang_label = tk.Label(self.header_bar, text="🌐")
        self.header_lang_label.pack(side=tk.LEFT, padx=(0, 3))
        self.lang_var = tk.StringVar(value=i18n.get_language().upper())
        self._lang_by_code = {code.upper(): code
                              for code, _ in i18n.available_languages()}
        lang_codes = sorted(self._lang_by_code)
        self.lang_menu = ttk.Combobox(
            self.header_bar, textvariable=self.lang_var, values=lang_codes,
            state='readonly', width=4)
        self.lang_menu.pack(side=tk.LEFT)
        self.lang_menu.bind('<<ComboboxSelected>>', self._on_language_selected)

        # === Верхний контейнер с двумя частями ===
        self.top_frame = tk.PanedWindow(self.main_frame, orient=tk.HORIZONTAL)
        self.main_frame.add(self.top_frame)

        # === ЛЕВЫЙ БЛОК (скроллируемый: на небольших экранах не влезает) ===
        self.left_frame = tk.Frame(self.top_frame, width=460)
        self.top_frame.add(self.left_frame, width=460, minsize=425)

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

        # --- Атлеты ---
        # === Атлеты + Скан атлетов: одна панель, вкладки нарисованы вручную
        # (ttk.Notebook на macOS aqua рисует толстую тематическую рамку
        # вокруг области табов с внутренними отступами - стилем не убираются) ===
        self.frame_athletes = tk.LabelFrame(self.right_frame, text=i18n.tr("Атлеты / Скан"))
        # Временно скрыто (стабилизация основного функционала): панель
        # создаётся (остальной код обращается к её виджетам), но не
        # добавляется в окно. Вернуть - раскомментировать add ниже
        # и ath_toggle в конце _build_... (см. 'Панель Атлеты / Скан').
        # self.right_frame.add(self.frame_athletes, width=235, stretch="never",
        #                      minsize=225)
        tabbar = tk.Frame(self.frame_athletes, bd=0, highlightthickness=0)
        tabbar.pack(fill=tk.X, padx=2, pady=(2, 0))
        self._athlete_tab_buttons = {}
        self._athlete_tab_frames = {}
        content = tk.Frame(self.frame_athletes, bd=0, highlightthickness=0)
        content.pack(fill=tk.BOTH, expand=True)
        for key, title in (('athletes', i18n.tr('👤 Атлеты')), ('scan', i18n.tr('🔍 Скан'))):
            btn = tk.Label(tabbar, text=title, cursor='hand2',
                           font=('Arial', 10), padx=6, pady=2)
            btn.pack(side=tk.LEFT)
            btn.bind('<Button-1>',
                     lambda e, k=key: self._select_athlete_tab(k))
            self._athlete_tab_buttons[key] = btn
            self._athlete_tab_frames[key] = tk.Frame(content,
                                                     bd=0, highlightthickness=0)
            self._athlete_tab_frames[key].place(relx=0, rely=0,
                                                relwidth=1, relheight=1)
        self.tab_segments = self._athlete_tab_frames['scan']
        self._select_athlete_tab('athletes')

        # Кнопки фильтров
        tab_athletes = self._athlete_tab_frames['athletes']
        self.filter_buttons_frame = tk.Frame(tab_athletes)
        self.filter_buttons_frame.pack(fill=tk.X, padx=2, pady=3)

        self.filter_all_button = tk.Button(self.filter_buttons_frame, text=i18n.tr("Все"),
                                           command=lambda: self.set_filter(i18n.tr("Все")))
        self.filter_all_button.pack(fill=tk.X, pady=2)
        self._attach_tooltip(self.filter_all_button, i18n.tr("Показать все попытки"))

        self.filter_unknown_button = tk.Button(self.filter_buttons_frame, text=i18n.tr("Не разобрано"),
                                               command=lambda: self.set_filter(i18n.tr("Неизвестно")))
        self.filter_unknown_button.pack(fill=tk.X, pady=2)
        self._attach_tooltip(self.filter_unknown_button,
                             i18n.tr("Попытки без привязки к атлету"))

        self.filter_confirm_button = tk.Button(self.filter_buttons_frame, text=i18n.tr("На подтверждение"),
                                               command=lambda: self.set_filter(i18n.tr("На подтверждение")))
        self.filter_confirm_button.pack(fill=tk.X, pady=2)
        self._attach_tooltip(self.filter_confirm_button,
                             i18n.tr("Попытки с авто-привязкой, требующие подтверждения"))

        self.confirm_auto_button = tk.Button(self.filter_buttons_frame,
                                             text=i18n.tr("Подтвердить все авто"),
                                             command=self.confirm_all_auto_assignments)
        self.confirm_auto_button.pack(fill=tk.X, pady=2)
        self._attach_tooltip(self.confirm_auto_button,
                             i18n.tr("Подтвердить все авто-привязки разом"))

        self.regenerate_thumbs_button = tk.Button(self.filter_buttons_frame,
                                                  text=i18n.tr("Обновить превью"),
                                                  command=self.start_thumbnail_regeneration)
        self.regenerate_thumbs_button.pack(fill=tk.X, pady=2)
        self._attach_tooltip(self.regenerate_thumbs_button,
                             i18n.tr("Пересоздать скриншоты всех попыток"))

        self.bank_detect_button = tk.Button(self.filter_buttons_frame,
                                            text=i18n.tr("Детекция по банкам"),
                                            command=self.start_bank_detection)
        self.bank_detect_button.pack(fill=tk.X, pady=2)
        self._attach_tooltip(self.bank_detect_button,
                             i18n.tr("Найти атлетов по банкам лиц/жилетов\n(вкладка Скан)"))

        # Контейнер для списка атлетов: скроллируемый (много атлетов)
        self.athletes_canvas = tk.Canvas(tab_athletes, highlightthickness=0)
        ath_sb = ttk.Scrollbar(tab_athletes, orient="vertical",
                               command=self.athletes_canvas.yview)
        self.athletes_container = tk.Frame(self.athletes_canvas)
        self.athletes_container.bind(
            "<Configure>",
            lambda e: self.athletes_canvas.configure(
                scrollregion=self.athletes_canvas.bbox("all")))
        self.athletes_canvas.create_window((0, 0), window=self.athletes_container,
                                           anchor="nw", width=210)
        self.athletes_canvas.configure(yscrollcommand=ath_sb.set)
        # порядок паковки важен: кнопка к низу и скроллбар вправо - ДО
        # канваса, иначе канвас (fill=both) забирает всю высоту/ширину
        self.button_add_athlete = tk.Button(tab_athletes, text=i18n.tr("+ Новый атлет"), command=self.add_athlete)
        self.button_add_athlete.pack(side=tk.BOTTOM, pady=3, padx=2, fill=tk.X)
        self._attach_tooltip(self.button_add_athlete, i18n.tr("Добавить атлета (имя вписывается вручную)"))
        ath_sb.pack(side="right", fill="y")
        self.athletes_canvas.pack(side="left", fill="both", expand=True,
                                  padx=(2, 0), pady=3)

        # === Вкладка Скан: статус банка + сегменты ===
        tab_segments = self._athlete_tab_frames['scan']
        self.bank_status_var = tk.StringVar(value="")
        tk.Label(tab_segments, textvariable=self.bank_status_var, fg='#555',
                 font=('Arial', 8)).pack(fill=tk.X, padx=3, pady=(3, 0))
        self.segments_canvas = tk.Canvas(tab_segments, highlightthickness=0)
        seg_sb = ttk.Scrollbar(tab_segments, orient="vertical",
                               command=self.segments_canvas.yview)
        self.segments_inner = tk.Frame(self.segments_canvas)
        self.segments_inner.bind(
            "<Configure>",
            lambda e: self.segments_canvas.configure(
                scrollregion=self.segments_canvas.bbox("all")))
        self.segments_canvas.create_window((0, 0), window=self.segments_inner,
                                           anchor="nw")
        self.segments_canvas.configure(yscrollcommand=seg_sb.set)
        self.segments_canvas.pack(side="left", fill="both", expand=True,
                                  padx=(2, 0), pady=3)
        seg_sb.pack(side="right", fill="y")
        self.update_segments_panel()

        # Инициализируем список атлетов
        self.update_athlete_list()

        # === ЛОГИ ===
        # Логи: сворачиваемая панель, по умолчанию скрыта.
        # Кнопка-язычок живёт в постоянной полосе внизу окна (под ней
        # зарезервировано 34px в отступе main_frame) - на низком окне
        # контент скроллится и никогда не оказывается под язычком.
        self.logs_bar = tk.Frame(self.root)
        self.logs_bar.place(relx=0.0, rely=1.0, x=14, y=-10,
                            anchor='sw', relwidth=1.0, width=-28, height=24)
        self.logs_btn = tk.Label(self.logs_bar, text=i18n.tr('▸ Логи'),
                                 cursor='hand2', font=('Arial', 10, 'bold'),
                                 padx=4, bg='#e8e8e8')
        self.logs_btn.pack(side=tk.LEFT, anchor='sw')
        self.logs_btn.bind('<Button-1>', lambda e: self._toggle_logs())
        self.frame_logs_wrap = tk.Frame(self.main_frame)
        self.main_frame.add(self.frame_logs_wrap)
        self.frame_logs = tk.LabelFrame(self.frame_logs_wrap, text=i18n.tr("Логи"))
        self.frame_logs.pack(fill=tk.BOTH, expand=True)
        # панель скрыта по умолчанию (прячем саму pane PanedWindow)
        self._logs_visible = False
        self.main_frame.paneconfigure(self.frame_logs_wrap, hide=True)

        # Копирование из панели логов: на Windows Ctrl+C в readonly Text
        # работает нестабильно - даём явные способы (кнопка + правый клик)
        copy_bar = tk.Frame(self.frame_logs)
        copy_bar.pack(side="top", fill="x")
        def _log_copy_all():
            self.root.clipboard_clear()
            self.root.clipboard_append(self.log_text.get('1.0', 'end-1c'))
            self.log(i18n.tr("Логи скопированы в буфер обмена"))
        copy_btn = tk.Button(copy_bar, text=i18n.tr("📋 Копировать всё"),
                             command=_log_copy_all)
        copy_btn.pack(side="right", padx=4, pady=2)
        self._attach_tooltip(copy_btn,
                             i18n.tr("Скопировать весь лог в буфер обмена\n"
                                     "(правый клик по тексту - копировать выделенное)"))
        def _log_copy_selection():
            try:
                txt = self.log_text.get('sel.first', 'sel.last')
            except tk.TclError:
                return
            if txt:
                self.root.clipboard_clear()
                self.root.clipboard_append(txt)

        # Создаем текстовое поле для логов с прокруткой
        self.log_text = tk.Text(self.frame_logs, height=6, wrap=tk.WORD)
        self.log_scrollbar = ttk.Scrollbar(self.frame_logs, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=self.log_scrollbar.set)

        # Размещаем текстовое поле и скроллбар
        self.log_text.pack(side="left", fill="both", expand=True)
        self.log_scrollbar.pack(side="right", fill="y")

        # Делаем текстовое поле только для чтения
        self.log_text.configure(state='disabled')
        log_menu = tk.Menu(self.log_text, tearoff=0)
        log_menu.add_command(label=i18n.tr("Копировать"),
                             command=_log_copy_selection)
        log_menu.add_command(label=i18n.tr("Копировать всё"),
                             command=_log_copy_all)
        self.log_text.bind('<Button-3>',
                           lambda e: log_menu.tk_popup(e.x_root, e.y_root))
        self.log_text.bind('<Control-a>',
                           lambda e: (self.log_text.tag_add('sel', '1.0', 'end-1c'), 'break')[1])

        # Схлопываемые панели левого блока (кнопка '-/+' в шапке)
        for f in (self.frame_files, self.frame_roi, self.frame_output):
            self._make_collapsible(f)

        # Справка '?' в шапке каждого блока - открывает справку
        # на соответствующем разделе docs/help.html
        self._add_help_badge(self.frame_files, 'files',
                             i18n.tr("Справка: Файлы"))
        self._add_help_badge(self.frame_roi, 'roi',
                             i18n.tr("Справка: Область интереса"))
        self._add_help_badge(self.frame_output, 'params',
                             i18n.tr("Справка: Настройки обработки"))
        self._add_help_badge(self.frame_attempts, 'player',
                             i18n.tr("Справка: попытки и плеер"))
        self._add_help_badge(self.frame_athletes, 'athletes',
                             i18n.tr("Справка: Атлеты и Скан"))
        self._add_help_badge(self.frame_logs, 'logs',
                             i18n.tr("Справка: Логи"))

        # Панель 'Атлеты / Скан': скрываемая целиком (кнопка-язычок внизу
        # справа; при скрытии панель попыток расширяется).
        # Временно скрыта вместе с панелью - вернуть вместе с right_frame.add
        # self._ath_pane_visible = True
        # self.ath_toggle = tk.Label(self.right_frame, text='⇥', cursor='hand2',
        #                            font=('Arial', 9, 'bold'), padx=3,
        #                            bg='#e8e8e8')
        # self.ath_toggle.place(relx=1.0, rely=1.0, x=-26, y=-4, anchor='se')
        # self.ath_toggle.bind('<Button-1>', lambda e: self._toggle_athletes())

        # колесо мыши: один глобальный обработчик для всех скроллируемых панелей
        self._setup_wheel_scrolling()

        # Плавающий выбор языка: поднимаем поверх всего (панели созданы
        # позже него и по z-порядку лежат выше)
        self.header_bar.lift()

    def _make_collapsible(self, frame):
        """Схлопывание панели: узкая шапка-строка с маленькой кнопкой
        '-/+' (тонкий бордер) в правом углу; шапка видна и в свернутом
        виде. На Tk 9 pack_forget не пересчитывает высоту контейнера,
        поэтому при сворачивании фиксируем высоту."""
        frame._collapse_info = {}
        header = tk.Frame(frame)
        frame._collapse_header = header
        kids = frame.winfo_children()
        if kids:
            header.pack(side=tk.TOP, fill=tk.X, before=kids[0])
        else:
            header.pack(side=tk.TOP, fill=tk.X)
        btn = tk.Label(header, text='−', cursor='hand2',
                       font=('Arial', 10, 'bold'), padx=5, pady=0,
                       bd=1, relief='solid', bg='#f0f0f0')
        btn.pack(side=tk.RIGHT, padx=3, pady=1)

        def toggle(_=None):
            frame._open = not getattr(frame, '_open', True)
            btn.config(text='−' if frame._open else '+')
            for w in frame.winfo_children():
                if w is header:
                    continue
                if frame._open:
                    info = frame._collapse_info.get(w)
                    if info:
                        try:
                            w.pack(**info)
                        except tk.TclError:
                            pass
                else:
                    if w not in frame._collapse_info:
                        try:
                            frame._collapse_info[w] = w.pack_info()
                        except tk.TclError:
                            pass
                    w.pack_forget()
            if frame._open:
                frame.pack_propagate(True)
                frame.configure(height=0)
            else:
                frame.pack_propagate(False)
                frame.configure(height=30)
                # фоновые апдейты могут перепаковать детей - повторно скрываем
                frame.winfo_toplevel().after_idle(rehide)

        def rehide():
            if not getattr(frame, '_open', True):
                for w in frame.winfo_children():
                    if w is not header and w.winfo_ismapped():
                        w.pack_forget()

        btn.bind('<Button-1>', toggle)
        frame._collapse_btn = btn
        frame._collapse_toggle = toggle
        return toggle

    def _open_help(self, anchor=None):
        """Открывает HTML-справку в браузере на языке интерфейса
        (docs/help.html - ru, docs/help.en.html - en; в PyInstaller - из
        распакованного бандла). anchor - id раздела (#files, #params, ...).
        macOS отдаёт браузеру file://-URL без query/fragment, поэтому для
        якоря копируем справку во временный файл, вшивая в неё автоскролл
        к разделу; без якоря открываем оригинал как есть."""
        import webbrowser
        base = getattr(sys, '_MEIPASS', None) or os.path.dirname(
            os.path.abspath(__file__))
        # справка на языке интерфейса: help.<lang>.html, fallback - ru
        lang = i18n.get_language()
        help_path = os.path.join(base, 'docs', f'help.{lang}.html')
        if not os.path.exists(help_path):
            help_path = os.path.join(base, 'docs', 'help.html')
        if not os.path.exists(help_path):
            messagebox.showinfo(i18n.tr("Справка"),
                                i18n.tr("Файл справки не найден: {path}", path=help_path))
            return
        open_path = help_path
        if anchor:
            try:
                import tempfile
                with open(help_path, encoding='utf-8') as f:
                    html = f.read()
                inject = (
                    '<script>window.addEventListener("load",function(){'
                    'var e=document.getElementById("' + anchor + '");'
                    'if(e){e.scrollIntoView();}});</script>')
                html = html.replace('</body>', inject + '</body>')
                fd, tmp = tempfile.mkstemp(suffix='.html', prefix='fshelp_')
                with os.fdopen(fd, 'w', encoding='utf-8') as f:
                    f.write(html)
                open_path = tmp
            except Exception:
                open_path = help_path   # не смогли - открываем без якоря
        # file://-URL: Windows-путь с backslash и кириллицей требует
        # правильного процентного кодирования
        uri = pathlib.Path(open_path).as_uri()
        if sys.platform == 'darwin':
            # webbrowser/open() на macOS не активирует браузер надёжно;
            # 'open location' - штатный URL-путь; Popen не ждёт -
            # фокус остаётся в браузере, а не возвращается в приложение
            try:
                subprocess.Popen(['osascript', '-e', f'open location "{uri}"'])
                return
            except Exception:
                pass
        try:
            webbrowser.open(uri)
        except Exception:
            webbrowser.open('file:///' + open_path.replace('\\', '/'))

    def _add_help_badge(self, frame, anchor, tooltip=None):
        """Кнопка '?' в шапке блока: открывает справку на разделе anchor
        (позиция - слева от кнопки схлопывания '-/+', как у 'Настроек')"""
        badge = tk.Label(frame, text='?', cursor='hand2',
                         font=('Arial', 10, 'bold'), padx=5, pady=0,
                         bd=1, relief='solid', fg='#0b57d0',
                         bg='#f0f0f0')
        badge.place(relx=1.0, x=-36, y=2, anchor='ne')
        badge.bind('<Button-1>', lambda e: self._open_help(anchor))
        if tooltip:
            self._attach_tooltip(badge, tooltip)
        return badge

    def _toggle_athletes(self):
        """Показать/скрыть правую панель 'Атлеты / Скан' (PanedWindow pane)"""
        if getattr(self, '_ath_pane_visible', True):
            self.right_frame.forget(self.frame_athletes)
            self.ath_toggle.config(text='⇤')
            self._ath_pane_visible = False
        else:
            # Tk 9: у panedwindow нет insert - панель атлетов всегда была
            # последней, поэтому просто add в конец
            self.right_frame.add(self.frame_athletes, width=235,
                                 stretch="never", minsize=225)
            self.ath_toggle.config(text='⇥')
            self._ath_pane_visible = True

    def _wheel_target(self, widget):
        """Скроллируемый канвас, в котором находится виджет (по цепочке
        родителей), или None"""
        targets = (self.left_canvas, self.attempts_canvas,
                   self.athletes_canvas, self.segments_canvas)
        w = widget
        while w is not None:
            if w in targets:
                return w
            w = getattr(w, 'master', None)
        return None

    def _setup_wheel_scrolling(self):
        """Один глобальный обработчик колеса: скроллит тот канвас, над которым
        курсор - включая дочерние виджеты панелей (Enter/Leave на канвасе не
        ловил: переход на ребёнок давал Leave и отключал скролл)."""
        debug = bool(os.environ.get('FREESTYLE_WHEEL_DEBUG'))
        dbg_log = os.path.join(self._app_folder, 'wheel_debug.log')

        def dbg(msg):
            if debug:
                try:
                    with open(dbg_log, 'a', encoding='utf-8') as f:
                        f.write(msg + '\n')
                except OSError:
                    pass

        def on_wheel(e):
            try:
                cls = e.widget.winfo_class()
                dbg(f"wheel cls={cls} delta={e.delta!r} w={e.widget} "
                    f"target={self._wheel_target(e.widget)}")
                if cls in ('Listbox', 'Text'):
                    return  # виджет скроллится сам
                canvas = self._wheel_target(e.widget)
                if canvas is not None:
                    canvas.yview_scroll(-1 if getattr(e, 'delta', 0) > 0 else 1,
                                        'units')
            except tk.TclError:
                pass
            except Exception:
                dbg('wheel handler error: ' + traceback.format_exc())

        pend = {'canvas': None, 'dy': 0, 'after_id': None}

        def on_touchpad_scroll(e):
            # Tk 9 на macOS: тачпад/тачпад-жесты мыши дают <TouchpadScroll>,
            # а не <MouseWheel>. Дельта упакована как (dX << 16) | (dY & 0xffff),
            # dY - малые точные значения (±1..±30); направление инвертировано
            # (см. tk::PreciseScrollDeltas в Tk 9).
            # Ивенты идут с частотой тачпада (~120 Гц) - перерисовка канваса
            # на каждый дёргает; накапливаем и применяем раз в ~16 мс.
            try:
                cls = e.widget.winfo_class()
                if cls in ('Listbox', 'Text', 'Scrollbar', 'TScrollbar'):
                    return  # скроллятся сами / нативная обработка
                canvas = self._wheel_target(e.widget)
                if canvas is None:
                    return
                raw = int(getattr(e, 'delta', 0) or 0)
                low = raw & 0xffff
                dy = low if low < 0x8000 else low - 0x10000
                if not dy:
                    return
                pend['canvas'] = canvas
                pend['dy'] += dy
                if pend['after_id'] is None:
                    pend['after_id'] = self.root.after(16, _flush_touchpad)
            except tk.TclError:
                pass
            except Exception:
                dbg('touchpad handler error: ' + traceback.format_exc())

        def _flush_touchpad():
            pend['after_id'] = None
            canvas, dy = pend['canvas'], pend['dy']
            pend['dy'] = 0
            if canvas is None or not dy:
                return
            try:
                # у canvas yview scroll не умеет pixels - скроллим
                # через moveto (как tk::ScrollByPixels в Tk 9)
                frac = canvas.yview()[0]
                h = canvas.winfo_height() or 1
                # скорость прокрутки - половина нативной (по отзыву)
                canvas.yview_moveto(frac - dy / h / 2)
            except tk.TclError:
                pass

        def on_wheel_x11(e):
            try:
                canvas = self._wheel_target(e.widget)
                if canvas is not None:
                    canvas.yview_scroll(-1 if e.num == 4 else 1, 'units')
            except tk.TclError:
                pass
        self.root.bind_all('<MouseWheel>', on_wheel)
        # TouchpadScroll - тип события Tk 9 (macOS CI-сборка собрана на Tk 8.6,
        # там его нет) - bind падал с "bad event type or keysym"
        try:
            self.root.bind_all('<TouchpadScroll>', on_touchpad_scroll)
        except tk.TclError:
            pass
        self.root.bind_all('<Button-4>', on_wheel_x11)
        self.root.bind_all('<Button-5>', on_wheel_x11)

    def _toggle_logs(self):
        """Показать/скрыть панель логов (скрываем pane PanedWindow)"""
        if getattr(self, '_logs_visible', False):
            self.main_frame.paneconfigure(self.frame_logs_wrap, hide=True)
            self.logs_btn.config(text=i18n.tr('▸ Логи'))
            self._logs_visible = False
        else:
            # Tk 9 не перераспределяет pane по reqsize - пересоздаём pane
            # и жёстко фиксируем сайфш: верхняя панель занимает всё, кроме
            # 1/6 высоты окна (панель логов = 1/6 экрана приложения)
            total = self.root.winfo_height()
            h = max(120, int(total / 6))
            self.main_frame.forget(self.frame_logs_wrap)
            self.main_frame.add(self.frame_logs_wrap, height=h, minsize=80,
                                stretch='never')

            def _assert_height():
                try:
                    # Классический PanedWindow при пере-добавлении pane
                    # НЕ растягивает панели - остаётся пустое место.
                    # Явно задаём высоты обеим панелям.
                    self.main_frame.paneconfigure(self.top_frame,
                                                  height=total - h - 6)
                    self.main_frame.paneconfigure(self.frame_logs_wrap,
                                                  height=h)
                except tk.TclError:
                    pass
            self.root.after(30, _assert_height)
            self.root.after(200, _assert_height)
            self.logs_btn.config(text=i18n.tr('▾ Логи'))
            self._logs_visible = True
        self.logs_btn.lift()

    def _tile_sims(self, attempt, store, banks):
        """Кандидаты атрибуции плитки [(атлет, похожесть)] по убыванию."""
        if attempt not in store or not banks:
            return []
        try:
            return sorted(((ath, self._attempt_athlete_sim(store[attempt], b)[0])
                           for ath, b in banks.items()), key=lambda kv: -kv[1])
        except Exception:
            return []

    def _preview_slowmo_factor(self):
        """Коэффициент слоумо для превью: источник истины - чекбокс+комбо"""
        return self._ui_slowmo_factor()

    def _attach_tooltip(self, widget, text):
        """Простой всплывающий хинт при наведении"""
        tip = {'tw': None}

        def enter(_):
            if tip['tw']:
                return
            # tr() возвращает TrStr (ключ+аргументы): переводим в момент
            # наведения - тултипы следуют за сменой языка в рантайме
            shown = i18n.tr(text.key, **text.args) if isinstance(text, i18n.TrStr) else text
            tw = tk.Toplevel(widget)
            tw.wm_overrideredirect(True)
            tw.wm_geometry(f"+{widget.winfo_rootx() + 12}+"
                           f"{widget.winfo_rooty() + widget.winfo_height() + 4}")
            tk.Label(tw, text=shown, bg="#ffffe0", relief="solid", borderwidth=1,
                     justify=tk.LEFT, font=('Arial', 9)).pack()
            tip['tw'] = tw

        def leave(_):
            if tip['tw']:
                tip['tw'].destroy()
                tip['tw'] = None

        widget.bind('<Enter>', enter)
        widget.bind('<Leave>', leave)


    @staticmethod
    def _still_time(attempt):
        """Время стоп-кадра попытки (реальные секунды): кадр, где атлет
        ближе всего к центру ROI (thumb_t сканера), иначе начало попытки."""
        t = getattr(attempt, 'thumb_t', None)
        return float(t if t is not None else attempt.start)

    def _save_attempt_still(self, video_path, out_path, t_real, slowmo=1):
        """Стоп-кадр из исходника на t_real (реальные секунды; позиция в
        файле = t_real * slowmo) в родном разрешении - через save_still,
        единую точку для всех превью. Возвращает True при успехе."""
        try:
            seek = float(t_real or 0.0) * (slowmo if slowmo and slowmo > 1 else 1)
            if save_still(self.get_absolute_path(video_path), out_path, seek):
                return True
        except Exception as e:
            self.log(i18n.tr("Ошибка создания скриншота {file}: {err}",
                             file=video_path, err=e), logging.WARNING)
            return False
        self.log(i18n.tr("Не удалось записать превью {file}",
                         file=os.path.basename(out_path)), logging.WARNING)
        return False

    def generate_thumbnail(self, video_path, output_path, t_s=3.0):
        """Превью нарезанной попытки из самого клипа (кадр на t_s, клип уже
        в реальном времени): догенерация, если превью потерялось. Полный
        кадр в родном разрешении (UI сам масштабирует при показе)."""
        return self._save_attempt_still(video_path, output_path, t_s)

    def smart_thumbnail(self, video_path, output_path):
        """Превью попытки: кадр, где каякер ближе к центру кадра и крупнее.
        Прогоняет YOLO по сэмплам клипа (~2/с, до 120 сэмплов)."""
        try:
            if self._thumb_model is None:
                from splitter import load_yolo_model
                self._thumb_model = load_yolo_model()
            model = self._thumb_model
            cap = open_capture(self.get_absolute_path(video_path))
            if not cap.isOpened():
                return False
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = n_frames / fps if fps > 0 else 0.0
            step_s = 0.5
            n_samples = min(int(duration / step_s) + 1, 120)
            step = max(1, round(n_frames / max(n_samples, 1)))
            best = None  # (score, frame)
            fi = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if fi % step == 0:
                    small = cv2.resize(frame, None, fx=0.4, fy=0.4)
                    res = model(small, verbose=False)[0]
                    H, W = frame.shape[:2]
                    for box in res.boxes:
                        if int(box.cls[0]) != 0 or float(box.conf[0]) < 0.4:
                            continue
                        x1, y1, x2, y2 = [c / 0.4 for c in box.xyxy[0].cpu().numpy()]
                        cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
                        dist = ((abs(cx - 0.5) * 2) ** 2 + (abs(cy - 0.5) * 2) ** 2) ** 0.5
                        area = max((x2 - x1) / W * (y2 - y1) / H, 1e-6)
                        score = float(box.conf[0]) * (1.0 - dist) * (area ** 0.25)
                        if best is None or score > best[0]:
                            best = (score, frame.copy())
                fi += 1
            cap.release()
            if best is None:
                return self.generate_thumbnail(os.path.basename(video_path),
                                               output_path)
            # полный кадр в родном разрешении клипа - как у всех превью
            # (UI сам масштабирует для показа)
            return imwrite_unicode(output_path, best[1],
                                   [cv2.IMWRITE_JPEG_QUALITY, STILL_JPEG_QUALITY])
        except Exception as e:
            self.log(f"Ошибка умного превью {video_path}: {e}", logging.ERROR)
            return False

    def regenerate_all_thumbnails(self):
        """Пересоздаёт превью всех попыток через smart_thumbnail (в воркере)."""
        try:
            if not os.path.exists(self.output_folder):
                return
            files = sorted(f for f in os.listdir(self.output_folder)
                           if f.endswith(".mp4"))
            for i, name in enumerate(files):
                if not self.processing:
                    break
                jpg = os.path.join(self.output_folder,
                                   f"{os.path.splitext(name)[0]}.jpg")
                if os.path.exists(jpg):
                    os.remove(jpg)
                self.smart_thumbnail(name, jpg)
                self.log(i18n.tr("Превью {i}/{n}: {name}", i=i + 1, n=len(files), name=name))
        except Exception as e:
            self.log(i18n.tr("Ошибка регенерации превью: {err}", err=e), logging.ERROR)
        finally:
            self.processing = False
            self.post_ui(lambda: self._after_worker_ui(False))
            self.post_ui(self.update_attempt_thumbnails)

    def start_thumbnail_regeneration(self):
        """Кнопка 'Обновить превью': блокирует кнопки и запускает воркер."""
        if self._warn_if_busy():
            return
        self.processing = True
        self.button_process.config(state=tk.DISABLED)
        self.button_stop.config(state=tk.NORMAL)
        self._start_worker(self.regenerate_all_thumbnails)

    def start_bank_detection(self):
        """Кнопка 'Детекция по банкам': автоатрибуция непривязанных попыток
        без пересканирования видео (для текущей и прошлых папок)."""
        if self.processing:
            messagebox.showinfo(i18n.tr("Информация"), i18n.tr("Идёт обработка - дождитесь завершения."))
            return
        if not any(files for files in self.athlete_mapping.values()) \
                and not self._base_banks():
            messagebox.showinfo(
                i18n.tr("Информация"),
                i18n.tr("Нет банков для детекции. Либо привяжите несколько попыток "
                        "к атлетам (кнопка ✓ или селектор - банк построится из "
                        "подтверждённых привязок), либо подгрузите базовый банк "
                        "(~/.FreestyleParser/banks/)."))
            return
        self.processing = True
        self.button_process.config(state=tk.DISABLED)
        self.button_stop.config(state=tk.NORMAL)
        self._start_worker(self._bank_detection_worker)

    def _profile_from_clip(self, name):
        """Короткая схема: профиль попытки из готового клипа (YOLO + OSNet
        на 2-3 лучших кропах)."""
        import attempts_v2
        if self._thumb_model is None:
            from splitter import load_yolo_model
            self._thumb_model = load_yolo_model()
        if self._embedder is None:
            self._embedder = attempts_v2.Embedder(attempts_v2.default_device())
        return attempts_v2.profile_from_clip(self.get_absolute_path(name),
                                             model=self._thumb_model,
                                             embedder=self._embedder)

    def _bank_detection_worker(self):
        """Детекция атлетов по банкам: профили попыток берутся из
        attempt_profiles.npz, отсутствующие досчитываются из клипов
        (2-3 кадра), попытки предлагаются по мере обработки - плитки
        обновляются постепенно (need_update_attempts + periodic_update)."""
        try:
            import attempts_v2
            self._prune_athlete_mapping()
            store = self._load_profile_store()
            clips = sorted(f for f in os.listdir(self.output_folder)
                           if f.endswith(".mp4") and f[:4].isdigit())
            missing = [n for n in clips
                       if n not in store
                       or float(np.linalg.norm(
                           store[n]['vest'][attempts_v2.VEST_DIM:])) < 1e-6]
            if missing:
                self.log(i18n.tr("Попыток без профиля: {n} - короткая схема "
                                 "(2-3 кадра из клипа на попытку)", n=len(missing)))
            # прошлые провизорные привязки пересматриваем вместе с новыми
            with self._assignments_lock:
                if self.attempt_assignments:
                    self.attempt_assignments = {}
                    self._save_assignments()
                    self.log(i18n.tr("Прошлые авто-привязки сняты - пересматриваю по банкам"))
            self.need_update_attempts = True
            # профили подтверждённых (маппинг) заполняем ПЕРВЫМИ - из них
            # строятся банки; иначе банки пусты и круг не размыкается
            mapped_names = {os.path.basename(f)
                            for files in self.athlete_mapping.values()
                            for f in files}
            for name in clips:
                if name not in mapped_names:
                    continue
                if name in store and float(np.linalg.norm(
                        store[name]['vest'][attempts_v2.VEST_DIM:])) >= 1e-6:
                    continue
                prof = self._profile_from_clip(name)
                if prof is None:
                    self.log(i18n.tr("  {name}: атлет в клипе не найден (нужен для банка)", name=name))
                    continue
                store[name] = prof
                self._save_profile_store(store)
                self.log(i18n.tr("  Профиль из клипа (банк): {name}", name=name))
            banks = self._athlete_banks(store)
            if not banks:
                self.log(i18n.tr("Банки пусты: нет подтверждённых атлетов и базовых банков. "
                                 "Привяжите попытки вручную или подтвердите сегмент - "
                                 "банк построится из их профилей"), logging.WARNING)
                return
            self.log(i18n.tr("Банки атлетов: {names}", names=', '.join(banks.keys())))
            assigned_names = {os.path.basename(f)
                              for files in self.athlete_mapping.values()
                              for f in files}
            n_auto = 0
            for name in clips:
                if not self.processing:
                    break
                with self._assignments_lock:
                    if name in assigned_names or name in self.attempt_assignments:
                        continue
                if name not in store or \
                        float(np.linalg.norm(
                            store[name]['vest'][attempts_v2.VEST_DIM:])) < 1e-6:
                    prof = self._profile_from_clip(name)
                    if prof is None:
                        self.log(i18n.tr("  {name}: атлет в клипе не найден - пропущена", name=name))
                        continue
                    store[name] = prof
                    self._save_profile_store(store)
                    self.log(i18n.tr("  Профиль из клипа: {name}", name=name))
                with self._assignments_lock:
                    if self._try_auto_assign(store, name, banks):
                        n_auto += 1
            self.log(i18n.tr("Детекция по банкам: предложено {n}", n=n_auto))
        except Exception as e:
            self.log(i18n.tr("Ошибка детекции по банкам: {err} {trace}", err=e,
                             trace=traceback.format_exc()),
                     logging.ERROR)
        finally:
            self.processing = False
            self.need_update_attempts = True
            self.root.after(0, lambda: self._after_worker_ui(False))
            self.root.after(0, self.update_athlete_list)

    def _on_selector_assign(self, attempt, choice):
        """Выбор атлета в селекторе на плитке превью."""
        if choice == i18n.tr('➕ Новый / поиск…'):
            name = self._ask_athlete(self.root)
            if not name:
                return
            self.assign_attempt_to_athlete(attempt, name)
            return
        if choice == i18n.tr('— снять'):
            self.remove_assignment(attempt)
        else:
            self.assign_attempt_to_athlete(attempt, choice)

    def _attribution_tip(self, attempt, assigned_athlete, srt):
        """Текст tooltip: кандидаты атрибуции с процентами (или текущий статус)."""
        if assigned_athlete:
            return i18n.tr("{athlete} — подтверждено", athlete=assigned_athlete)
        if not srt:
            return None
        tip = ', '.join(f'{a} {s * 100:.0f}%' for a, s in srt[:2])
        auto = self.attempt_assignments.get(attempt)
        if auto and len(srt) > 1:
            tip += i18n.tr("\nвторой кандидат: {athlete} {percent:.0f}%",
                           athlete=srt[1][0], percent=srt[1][1] * 100)
        return tip

    def _bind_tooltip(self, widget, text):
        """Простой tooltip при наведении."""
        tip_win = {'w': None}

        def enter(_):
            if tip_win['w']:
                return
            x = widget.winfo_rootx() + 10
            y = widget.winfo_rooty() + widget.winfo_height() + 5
            w = tk.Toplevel(widget)
            w.wm_overrideredirect(True)
            w.wm_geometry(f"+{x}+{y}")
            tk.Label(w, text=text, bg='#ffffe0', relief=tk.SOLID, bd=1,
                     font=('Arial', 9), justify=tk.LEFT).pack()
            tip_win['w'] = w

        def leave(_):
            if tip_win['w']:
                tip_win['w'].destroy()
                tip_win['w'] = None

        widget.bind('<Enter>', enter)
        widget.bind('<Leave>', leave)

    @staticmethod
    def _short(s, n=16):
        """Обрезка длинного имени с многоточием (вёрстка плиток/строк)"""
        s = str(s)
        return s if len(s) <= n else s[:n - 1] + '…'

    def _athlete_chip(self, parent, current, choices, on_pick,
                      bg='#b0b0b0', fg='white', on_open=None):
        """Цветной чип-селектор атлета: tk.Label + tk.Menu. OptionMenu не
        используем - на macOS aqua он игнорирует bg. Один элемент вместо
        пары 'статус + селектор' - вдвое компактнее. on_open - действие при
        открытии меню (в плеере: пауза)."""
        chip = tk.Label(parent, text=self._short(current or i18n.tr('— выбрать —'), 14),
                        bg=bg, fg=fg, cursor='hand2', font=('Arial', 8),
                        padx=4, pady=1)
        # меню создаётся при первом клике: на плитках сетки их сотни,
        # а tk.Menu с десятками пунктов на каждую плитку заметно тормозил
        # открытие дня
        menu_holder = []

        def popup(_e):
            if on_open:
                on_open()
            if not menu_holder:
                menu = tk.Menu(chip, tearoff=0, font=('Arial', 8))
                for ch in choices:
                    menu.add_command(label=ch, command=lambda c=ch: on_pick(c))
                menu_holder.append(menu)
            menu_holder[0].tk_popup(chip.winfo_rootx(),
                                    chip.winfo_rooty() + chip.winfo_height())

        chip.bind('<Button-1>', popup)
        return chip

    def _athlete_names(self):
        """Все известные имена: маппинг папки + личный реестр + базовые банки."""
        names = list(self.athlete_mapping)
        names += [n for n in self._registry_banks() if n not in names]
        names += [n for n in self._base_banks() if n not in names]
        return names

    def _ask_athlete(self, parent):
        """Диалог 'Новый/Поиск': живые подсказки из всех банков (по началу
        имени), лупа - поиск по вхождению, внизу явная кнопка 'Создать'.
        Возвращает имя или None."""
        names = self._athlete_names()
        win = tk.Toplevel(parent)
        win.title(i18n.tr("Атлет: выбрать или создать"))
        win.transient(parent)
        win.resizable(False, False)
        result = {'name': None}

        top = tk.Frame(win)
        top.pack(fill=tk.X, padx=8, pady=(8, 2))
        ent = tk.Entry(top, font=('Arial', 11))
        ent.pack(side=tk.LEFT, fill=tk.X, expand=True)
        mode = {'substr': False}
        mag = tk.Label(top, text='🔍', font=('Arial', 11), cursor='hand2')
        mag.pack(side=tk.LEFT, padx=(4, 0))

        lb = tk.Listbox(win, height=8, font=('Arial', 10), exportselection=False)
        lb.pack(fill=tk.BOTH, expand=True, padx=8, pady=2)

        bottom = tk.Frame(win)
        bottom.pack(fill=tk.X, padx=8, pady=(2, 8))
        create_btn = tk.Button(bottom, text=i18n.tr('➕ Создать'), bd=1,
                               font=('Arial', 9), cursor='hand2')
        create_btn.pack(fill=tk.X)

        def refresh(*_):
            q = ent.get().strip().casefold()
            lb.delete(0, tk.END)
            lb.selection_clear(0, tk.END)
            if not q:
                pool = names
            elif mode['substr']:
                pool = [n for n in names if q in n.casefold()]
            else:
                pool = [n for n in names if n.casefold().startswith(q)]
            for n in pool[:20]:
                lb.insert(tk.END, n)
            name = ent.get().strip()
            create_btn.config(text=i18n.tr("➕ Создать «{name}»", name=self._short(name, 24))
                              if name else i18n.tr('➕ Создать'))

        def toggle_mode(_=None):
            mode['substr'] = not mode['substr']
            mag.config(bg='#4a90d9' if mode['substr'] else '')
            refresh()

        def pick(_=None):
            sel = lb.curselection()
            if sel:
                result['name'] = lb.get(sel[0])
            win.destroy()

        def create(_=None):
            name = ent.get().strip()
            if name:
                result['name'] = name
            win.destroy()

        def on_enter(_=None):
            pick() if lb.curselection() else create()

        def on_nav(e):
            if not lb.size():
                return 'break'
            cur = lb.curselection()[0] if lb.curselection() else -1
            nxt = max(0, min(lb.size() - 1, cur + (1 if e.keysym == 'Down' else -1)))
            lb.selection_clear(0, tk.END)
            lb.selection_set(nxt)
            lb.see(nxt)
            return 'break'

        mag.bind('<Button-1>', toggle_mode)
        create_btn.config(command=create)
        lb.bind('<Double-Button-1>', pick)
        lb.bind('<Return>', pick)
        ent.bind('<Return>', on_enter)
        ent.bind('<Down>', on_nav)
        ent.bind('<Up>', on_nav)
        ent.bind('<Escape>', lambda e: win.destroy())
        win.bind('<Escape>', lambda e: win.destroy())
        ent.bind('<KeyRelease>', refresh)

        win.grab_set()
        ent.focus_set()
        refresh()
        win.wait_window(win)
        return result['name']

    def _athlete_selector(self, parent, key, on_pick, expand=False, names=None,
                          on_open=None, on_confirm=None):
        """Общий контрол атрибуции попытки: цветной чип-селектор (зелёный -
        подтверждено, оранжевый - авто-предложение) + кнопка ✓% для авто.
        Один компонент для плиток сетки и плеера. Возвращает (фрейм, refresh)."""
        frame = tk.Frame(parent)
        confirm_fn = on_confirm or (lambda k, b: self.confirm_assignment(k, b))

        def refresh():
            for w in frame.winfo_children():
                w.destroy()
            assigned = next((a for a, files in self.athlete_mapping.items()
                             if key in files), None)
            auto = self.attempt_assignments.get(key)
            choices = [i18n.tr('— снять'), i18n.tr('➕ Новый / поиск…')] + (names or self._athlete_names())
            if assigned:
                chip = self._athlete_chip(frame, assigned, choices, on_pick,
                                          bg='#4caf50', on_open=on_open)
                self._bind_tooltip(chip, assigned)
            elif auto:
                chip = self._athlete_chip(frame, auto.get('athlete', '?'),
                                          choices, on_pick, bg='#ff9800',
                                          on_open=on_open)
                self._bind_tooltip(chip, auto.get('athlete', '?'))
                ok = tk.Label(frame, text=f"✓{auto.get('sim', 0) * 100:.0f}%",
                              bg='#4caf50', fg='white',
                              font=('Arial', 8, 'bold'), cursor='hand2',
                              padx=3, pady=1)
                ok.bind('<Button-1>',
                        lambda e, k=key, b=auto.get('athlete'):
                            confirm_fn(k, b))
                ok.pack(side=tk.LEFT)
            else:
                chip = self._athlete_chip(frame, None, choices, on_pick)
            chip.pack(side=tk.LEFT, fill=tk.X, expand=expand)

        refresh()
        return frame, refresh

    def _build_attr_row(self, parent, attempt, srt):
        """Строка атрибуции на плитке (общий компонент _athlete_selector)."""
        attr_frame = tk.Frame(parent)
        attr_frame.pack(fill=tk.X)
        self._attempt_attr_frames[attempt] = attr_frame
        if not (self._athlete_names()
                or self.attempt_assignments.get(attempt)
                or any(attempt in f for f in self.athlete_mapping.values())):
            return attr_frame
        # порядок в меню: кандидаты по похожести, потом остальные
        ordered = [ath for ath, _ in srt]
        ordered += [ath for ath in self.athlete_mapping if ath not in ordered]
        ordered += [ath for ath in self._base_banks() if ath not in ordered]
        sel, _ = self._athlete_selector(
            attr_frame, attempt,
            lambda ch, a=attempt: self._on_selector_assign(a, ch),
            expand=True, names=ordered)
        sel.pack(fill=tk.X)
        return attr_frame

    def _on_segment_select(self, seg, choice):
        """Выбор атлета в селекторе строки сегмента."""
        if choice == i18n.tr('➕ Новый / поиск…'):
            name = self._ask_athlete(self.root)
            if not name:
                return
            self.confirm_segment(seg, name)
            return
        if choice == i18n.tr('— снять'):
            self.remove_segment_assignment(seg)
        else:
            self.confirm_segment(seg, choice)

    def _select_athlete_tab(self, key):
        """Ручные вкладки панели 'Атлеты / Скан': подсветка + показ фрейма"""
        if not hasattr(self, '_athlete_tab_buttons'):
            return
        for k, btn in self._athlete_tab_buttons.items():
            active = (k == key)
            btn.configure(bg='#ffffff' if active else '#d8d8d8',
                          font=('Arial', 10, 'bold') if active
                          else ('Arial', 10))
        self._athlete_tab_frames[key].tkraise()

    def _raise_scan_tab(self):
        """Автопереключение на вкладку 'Скан' (после завершения скана атлетов)"""
        if hasattr(self, '_athlete_tab_buttons'):
            self._select_athlete_tab('scan')

    def _update_scan_tab_title(self):
        """Заголовок вкладки Скан: счётчик неподтверждённых + статус банка"""
        if not hasattr(self, '_athlete_tab_buttons'):
            return
        pending = sum(1 for s in self.athlete_segments if not s.get('confirmed'))
        btn = self._athlete_tab_buttons.get('scan')
        if btn is not None:
            btn.configure(text=i18n.tr("🔍 Скан ({pending})", pending=pending) if pending else i18n.tr("🔍 Скан"))
        n_base = len(self._base_banks())
        n_personal = len(self._registry_banks())
        self.bank_status_var.set(
            i18n.tr("Банк: база {n_base} + ваши {n_personal}", n_base=n_base, n_personal=n_personal)
            if (n_base or n_personal) else
            i18n.tr("Банк пуст: подтвердите атлета -\nдальше программа узнает сама"))

    def update_segments_panel(self):
        """Вкладка 'Скан': строки сегментов с атрибуцией и переходом
        к моменту в исходнике по двойному клику."""
        if not hasattr(self, 'segments_inner'):
            return
        self._update_scan_tab_title()
        for w in self.segments_inner.winfo_children():
            w.destroy()
        if not self.athlete_segments:
            tk.Label(self.segments_inner,
                     text=i18n.tr("Сегментов нет.\nЗапустите скан атлетов\n(сохранять - выкл, атлеты - вкл)"),
                     fg='#777', justify=tk.LEFT).pack(pady=8, anchor='w')
            return
        names = list(self.athlete_mapping)
        names += [n for n in self._registry_banks() if n not in names]
        # имена базовых банков доступны для привязки без ручного ввода
        names += [n for n in self._base_banks() if n not in names]
        filt = self.filter_var.get()
        for seg in sorted(self.athlete_segments,
                          key=lambda s: (s.get('file', ''), s.get('start', 0))):
            athlete = seg.get('athlete')
            if filt == i18n.tr('Неизвестно') and athlete:
                continue
            if filt == i18n.tr('На подтверждение') and seg.get('confirmed'):
                continue
            if filt not in (i18n.tr('Все'), i18n.tr('Неизвестно'), i18n.tr('На подтверждение')) \
                    and athlete != filt:
                continue
            row = tk.Frame(self.segments_inner)
            row.pack(fill=tk.X, pady=1)
            seg_choices = [i18n.tr('— снять'), i18n.tr('➕ Новый / поиск…')] + names
            if seg.get('confirmed'):
                chip = self._athlete_chip(
                    row, f"{athlete}", seg_choices,
                    lambda ch, s=seg: self._on_segment_select(s, ch),
                    bg='#4caf50')
            elif athlete:
                chip = self._athlete_chip(
                    row, f"{athlete}", seg_choices,
                    lambda ch, s=seg: self._on_segment_select(s, ch),
                    bg='#ff9800')
                ok = tk.Label(row, text=f"✓{seg.get('sim', 0) * 100:.0f}%",
                              bg='#4caf50', fg='white',
                              font=('Arial', 8, 'bold'), cursor='hand2',
                              padx=3, pady=1)
                ok.bind('<Button-1>',
                        lambda e, s=seg, b=athlete: self.confirm_segment(s, b))
                ok.pack(side=tk.LEFT)
            else:
                chip = self._athlete_chip(
                    row, None, seg_choices,
                    lambda ch, s=seg: self._on_segment_select(s, ch))
            chip.pack(side=tk.LEFT)
            if athlete:
                self._bind_tooltip(chip, athlete)
            t0, t1 = seg.get('start', 0.0), seg.get('end', 0.0)
            info = tk.Label(
                row, font=('Arial', 8),
                text=f"{os.path.splitext(seg.get('file', '?'))[0]}  "
                     f"{int(t0 // 60)}:{t0 % 60:04.1f}–{int(t1 // 60)}:{t1 % 60:04.1f}")
            info.pack(side=tk.LEFT, padx=(4, 0))
            for w in (row, info):
                w.bind('<Double-1>',
                       lambda e, s=seg: self.open_video(
                           s.get('source'), at_real_seconds=s.get('thumb_t')))

    def _get_attempt_sims(self, attempt):
        """Похожести попытки на банки атлетов, по убыванию."""
        try:
            store = self._load_profile_store()
            banks = self._athlete_banks(store)
            if attempt in store and banks:
                return sorted(((ath, self._attempt_athlete_sim(store[attempt], b)[0])
                               for ath, b in banks.items()), key=lambda kv: -kv[1])
        except Exception:
            pass
        return []

    def _refresh_attempt_tile(self, attempt):
        """Обновляет строку атрибуции одной плитки, не пересобирая сетку
        (скролл сохраняется)."""
        attr_frame = self._attempt_attr_frames.get(attempt)
        label = self._attempt_labels.get(attempt)
        if not attr_frame or not attr_frame.winfo_exists():
            if any(c[0] == attempt for cells in getattr(self, '_tile_pending', {}).values()
                   for c in cells):
                return  # плитка ещё не нарисована (вне экрана) - нарисуется актуальной
            self.update_attempt_thumbnails()
            return
        for w in attr_frame.winfo_children():
            w.destroy()
        srt = self._get_attempt_sims(attempt)
        self._build_attr_row(attr_frame, attempt, srt)
        if label is not None and label.winfo_exists():
            assigned_athlete = next((ath for ath, files in self.athlete_mapping.items()
                                     if attempt in files), None)
            tip = self._attribution_tip(attempt, assigned_athlete, srt)
            if tip:
                self._bind_tooltip(label, tip)

    def show_attempt_context_menu(self, event, attempt):
        """Контекстное меню плитки: подтвердить / привязать / снять."""
        assigned_athlete = next((ath for ath, files in self.athlete_mapping.items()
                                 if attempt in files), None)
        auto = self.attempt_assignments.get(attempt)
        menu = tk.Menu(self.root, tearoff=0)
        if auto and not assigned_athlete:
            menu.add_command(label=i18n.tr("Подтвердить: {athlete}", athlete=auto.get('athlete')),
                             command=lambda a=attempt, b=auto.get('athlete'):
                             self.confirm_assignment(a, b))
        athletes = [ath for ath, _ in self._get_attempt_sims(attempt)]
        athletes += [ath for ath in self.athlete_mapping if ath not in athletes]
        for ath in athletes:
            if ath != assigned_athlete:
                menu.add_command(label=i18n.tr("Привязать: {athlete}", athlete=ath),
                                 command=lambda a=attempt, b=ath:
                                 self.assign_attempt_to_athlete(a, b))
        if assigned_athlete or auto:
            menu.add_separator()
            menu.add_command(label=i18n.tr("Снять привязку"),
                             command=lambda a=attempt: self.remove_assignment(a))
        if menu.index(tk.END) is not None and menu.index(tk.END) > 0:
            menu.tk_popup(event.x_root, event.y_root)


    def open_video(self, filename, at_real_seconds=None):
        """Открывает видео в VLC/QuickTime; at_real_seconds - реальная секунда
        исходника (для сегментов скана), пересчитывается в файловое время."""
        try:
            # Преобразуем относительный путь в абсолютный
            abs_path = self.get_absolute_path(filename)
            if not os.path.exists(abs_path):
                self.log(i18n.tr("Файл не найден: {file}", file=abs_path))
                return

            if at_real_seconds is not None and self._active_slowmo_factor > 1:
                t_seek = at_real_seconds * self._active_slowmo_factor
            else:
                t_seek = at_real_seconds if at_real_seconds is not None else 0.7

            if sys.platform == "darwin":  # macOS
                # Скрипт открывает файл и сразу запускает воспроизведение
                applescript = f'''
                tell application "QuickTime Player"
                    activate
                    open POSIX file "{abs_path}"
                    delay 0.5
                    tell document 1
                        try
                            set sound volume to 0.05
                        end try
                        set ts to time scale
                        set current time to (ts * {t_seek:.3f}) as integer
                        play
                    end tell
                end tell
                '''
                subprocess.Popen(["osascript", "-e", applescript], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                # subprocess.run(["open", "-a", "QuickTime Player", abs_path])
                # subprocess.Popen(['open', '-a', 'VLC', abs_path])
            elif sys.platform == "win32":  # Windows
                # Пробуем найти VLC в стандартных местах установки
                vlc_paths = [
                    r"C:\Program Files\VideoLAN\VLC\vlc.exe",
                    r"C:\Program Files (x86)\VideoLAN\VLC\vlc.exe",
                    "vlc"  # Пробуем системный путь
                ]
                
                vlc_found = False
                for vlc_path in vlc_paths:
                    try:
                        if os.path.exists(vlc_path) or vlc_path == "vlc":
                            subprocess.Popen([vlc_path, f"--start-time={t_seek:.2f}", abs_path])
                            vlc_found = True
                            break
                    except Exception:
                        continue
                
                if not vlc_found:
                    # Если VLC не найден, пробуем открыть файл системным способом
                    os.startfile(abs_path)
            else:  # Linux
                subprocess.Popen(['vlc', f"--start-time={t_seek:.2f}", abs_path])

            self.log(i18n.tr("Открыто видео: {file}", file=filename))
        except Exception as e:
            self.log(i18n.tr("Ошибка при открытии видео: {err}", err=str(e)))
            # Пробуем открыть файл системным способом как запасной вариант
            try:
                os.startfile(abs_path)
            except Exception as e2:
                self.log(i18n.tr("Не удалось открыть файл системным способом: {err}", err=str(e2)))


    def on_attempt_drag_start(self, event, attempt):
        """Обработчик начала перетаскивания попытки"""
        # Сохраняем начальные координаты
        self.drag_start_x = event.x_root
        self.drag_start_y = event.y_root
        self.drag_attempt = attempt

        # Запускаем таймер для проверки, является ли это перетаскиванием
        self.drag_timer = self.root.after(200, self.check_drag)

    def check_drag(self):
        """Проверяет, является ли действие перетаскиванием"""
        if not hasattr(self, 'drag_start_x'):
            return

        # Если курсор сдвинулся достаточно далеко, начинаем перетаскивание
        if (abs(self.root.winfo_pointerx() - self.drag_start_x) > 5 or
                abs(self.root.winfo_pointery() - self.drag_start_y) > 5):
            self.start_drag()
        else:
            # Если курсор не сдвинулся, это был клик
            self.root.after_cancel(self.drag_timer)

    def start_drag(self):
        """Начинает перетаскивание"""
        if not hasattr(self, 'drag_attempt'):
            return

        # Создаем окно для перетаскивания
        self.drag_window = tk.Toplevel(self.root)
        self.drag_window.overrideredirect(True)
        self.drag_window.attributes('-alpha', 0.7)

        # Создаем метку с изображением
        thumbnail_path = os.path.join(self.output_folder, f"{os.path.splitext(self.drag_attempt)[0]}.jpg")
        if os.path.exists(thumbnail_path):
            try:
                photo = self._fit_photo(thumbnail_path, 100, 75)
                label = tk.Label(self.drag_window, image=photo)
                label.image = photo
                label.pack()
            except Exception as e:
                self.log(i18n.tr("Ошибка при создании превью для перетаскивания: {err}", err=str(e)))

        # Размещаем окно под курсором
        x = self.root.winfo_pointerx() - 50
        y = self.root.winfo_pointery() - 37
        self.drag_window.geometry(f"+{x}+{y}")

        # Запускаем обновление позиции
        self.update_drag_window()

    def update_drag_window(self):
        # Реализация обновления позиции окна перетаскивания
        pass


def _acquire_single_instance_lock():
    """Защита от второго экземпляра: медленный старт (распаковка exe,
    загрузка моделей) провоцирует повторный клик по иконке - открывалось
    два окна. Держим localhost-сокет на фиксированном порту; если занят -
    приложение уже запущено."""
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(('127.0.0.1', 54321))
        sock.listen(1)
        return sock
    except OSError:
        return None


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
