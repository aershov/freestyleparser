"""Файлы дня: выбранные исходники (блок «Файлы»), их наличие на диске,
отметки обработки processed.yaml, выбор рабочей папки дня (📅 / 📂 /
«Изменить») и переключение на неё (on_output_folder_changed: перезагрузка
состояния дня и перерисовка панелей). Вынесено из app.py без изменения
поведения.

Чистые функции - вверху модуля (покрыты тестами), методы приложения -
в DayFilesMixin (FreestyleParserApp наследует его). Mixin опирается на
атрибуты и методы приложения: output_folder, selected_files, log,
create_canvas_from_video, _apply_sources_state, load_processing_config,
load_candidates, load_ratings, update_attempt_thumbnails и др.
"""

import calendar
import datetime
import logging
import os
import re
import subprocess
import sys
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import yaml

import i18n
from utils import detect_slowmo_factor, find_default_video_folder


# === Чистые функции ===

def base_folder():
    """Корень папок дней: ~/Desktop/FreestyleParser."""
    return os.path.expanduser("~/Desktop/FreestyleParser")


def natural_key(path):
    """Натуральный ключ сортировки файлов: CAM2 перед CAM10."""
    name = os.path.basename(path).lower()
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', name)]


def list_day_folders(base):
    """Подпапки base для выпадающего списка: папки дней (YYYY-MM-DD...) -
    от новых к старым, прочие - после них по алфавиту. Скрытые (.xxx)
    пропускаются; base нет - пустой список."""
    try:
        names = [n for n in os.listdir(base)
                 if not n.startswith('.') and os.path.isdir(os.path.join(base, n))]
    except OSError:
        return []
    dated = sorted((n for n in names if re.match(r'\d{4}-\d{2}-\d{2}', n)), reverse=True)
    other = sorted((n for n in names if n not in dated), key=str.lower)
    return dated + other


def day_folder_dates(base):
    """Даты (datetime.date) подпапок base с именем ровно YYYY-MM-DD.
    Содержимое папки не важно - важен сам факт."""
    dates = set()
    if not os.path.isdir(base):
        return dates
    for name in os.listdir(base):
        if not os.path.isdir(os.path.join(base, name)):
            continue
        try:
            dates.add(datetime.date.fromisoformat(name))
        except ValueError:
            continue
    return dates


def sources_state(selected_files):
    """('none' | 'missing' | 'partial' | 'ok', нет на диске, всего).
    none - файлы не выбраны (первичная обработка), missing - выбраны,
    но ни одного нет (флешка не подключена / исходники удалены)."""
    files = [f for f in selected_files if isinstance(f, str)]
    if not files:
        return 'none', 0, 0
    missing = sum(1 for f in files if not os.path.exists(f))
    if missing == len(files):
        return 'missing', missing, len(files)
    return ('partial' if missing else 'ok'), missing, len(files)


def available_sources(selected_files):
    """Выбранные исходники, которые реально есть на диске."""
    return [f for f in selected_files
            if isinstance(f, str) and os.path.exists(f)]


def is_same_file_in(path, files):
    """True, если path - один из files (без учета регистра: на
    кейс-независимых ФС 0001.mp4 и 0001.MP4 - один и тот же файл)."""
    try:
        target = os.path.normcase(os.path.abspath(path))
        for f in files:
            if os.path.normcase(os.path.abspath(f)) == target:
                return True
    except Exception:
        pass
    return False


def processed_path(folder):
    """Файл отметок обработанных исходников в папке дня."""
    return os.path.join(folder, 'processed.yaml')


def load_processed(path):
    """{ключ исходника: {'strategy', 'when'}} из processed.yaml (ключ -
    см. processed_key); нет файла / битый файл / не словарь - пустой
    словарь."""
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as fh:
                data = yaml.safe_load(fh)
            return data if isinstance(data, dict) else {}
        except Exception:
            pass
    return {}


# Ключ отметки processed.yaml - «имя|размер в байтах» (например
# '00011.MTS|1048576'): одноимённые файлы с разных карт различаются,
# а от точки монтирования (/Volumes/LUMIX vs «LUMIX 1») ключ не зависит.
# Старые отметки - просто имя файла: читаются как отметка для любого
# файла с этим именем.
_KEY_SEP = '|'


def processed_key(path):
    """Ключ отметки для исходника path. Размер не узнать (файла нет на
    диске) - None: новую отметку не поставить, искать только по имени."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return None
    return f"{os.path.basename(path)}{_KEY_SEP}{size}"


def processed_mark(data, path):
    """Отметка исходника path из словаря processed.yaml или None.
    Сначала ключ «имя|размер», затем старая запись по имени файла.
    Файла нет на диске - отметка по имени: «имя|любой размер» или
    старая запись."""
    base = os.path.basename(path)
    key = processed_key(path)
    if key is not None:
        mark = data.get(key)
        return mark if mark is not None else data.get(base)
    if base in data:
        return data[base]
    prefix = base + _KEY_SEP
    for k, mark in data.items():
        if isinstance(k, str) and k.startswith(prefix):
            return mark
    return None


def drop_processed_marks(data, path):
    """Удаляет из data отметки исходника path: ключ «имя|размер» и старую
    запись по имени. Файла нет на диске - все «имя|*». True, если что-то
    удалено."""
    base = os.path.basename(path)
    key = processed_key(path)
    if key is not None:
        keys = [key, base]
    else:
        prefix = base + _KEY_SEP
        keys = [base] + [k for k in data
                         if isinstance(k, str) and k.startswith(prefix)]
    changed = False
    for k in keys:
        if k in data:
            del data[k]
            changed = True
    return changed


class DatePicker(tk.Toplevel):
    """Простой модальный диалог выбора дня (без внешних зависимостей).
    После wait_window(dialog) результат в dialog.result (datetime.date или None)."""

    MONTHS = ['Январь', 'Февраль', 'Март', 'Апрель', 'Май', 'Июнь', 'Июль',
              'Август', 'Сентябрь', 'Октябрь', 'Ноябрь', 'Декабрь']
    WEEKDAYS = ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс']

    def __init__(self, parent, initial=None, marked_dates=None):
        super().__init__(parent)
        self.title(i18n.tr("Выберите день"))
        self.resizable(False, False)
        self.transient(parent)
        self.result = None
        # дни, за которые есть папки с попытками - выделяются в сетке
        self.marked = marked_dates or set()
        if initial is not None:
            self.year, self.month = initial.year, initial.month
        else:
            today = datetime.date.today()
            self.year, self.month = today.year, today.month

        header = tk.Frame(self)
        header.pack(fill=tk.X, padx=8, pady=6)
        tk.Button(header, text="◀", width=3, command=lambda: self._shift(-1)).pack(side=tk.LEFT)
        self.month_label = tk.Label(header, width=16, font=('Arial', 11, 'bold'))
        self.month_label.pack(side=tk.LEFT, expand=True)
        tk.Button(header, text="▶", width=3, command=lambda: self._shift(1)).pack(side=tk.LEFT)

        self.grid_frame = tk.Frame(self)
        self.grid_frame.pack(padx=8, pady=4)

        buttons = tk.Frame(self)
        buttons.pack(fill=tk.X, padx=8, pady=6)
        tk.Button(buttons, text=i18n.tr("Сегодня"), command=self._pick_today).pack(side=tk.LEFT)
        tk.Button(buttons, text=i18n.tr("Отмена"), command=self.destroy).pack(side=tk.RIGHT)

        self._render()
        self.grab_set()

    def _render(self):
        for w in self.grid_frame.winfo_children():
            w.destroy()
        self.month_label.config(text=f"{i18n.tr(self.MONTHS[self.month - 1])} {self.year}")
        for i, wd in enumerate(self.WEEKDAYS):
            tk.Label(self.grid_frame, text=i18n.tr(wd), width=4).grid(row=0, column=i)
        today = datetime.date.today()
        for r, week in enumerate(calendar.monthcalendar(self.year, self.month), start=1):
            for c, day in enumerate(week):
                if not day:
                    tk.Label(self.grid_frame, width=4).grid(row=r, column=c)
                    continue
                d = datetime.date(self.year, self.month, day)
                marked = d in self.marked
                if d == today:
                    text = f"•{day}"
                elif marked:
                    text = f"{day} •"
                else:
                    text = str(day)
                btn = tk.Button(self.grid_frame, text=text, width=4,
                                command=lambda dd=d: self._pick(dd))
                if marked:
                    btn.config(font=('Arial', 10, 'bold'))
                btn.grid(row=r, column=c)

    def _shift(self, delta):
        m = self.month + delta
        if m < 1:
            m, self.year = 12, self.year - 1
        elif m > 12:
            m, self.year = 1, self.year + 1
        self.month = m
        self._render()

    def _pick(self, d):
        self.result = d
        self.destroy()

    def _pick_today(self):
        self._pick(datetime.date.today())


class DayFilesMixin:
    """Методы FreestyleParserApp для блока «Файлы» и папки дня."""

    def _build_files_block(self):
        """Блок «Файлы» левой панели: входные файлы + выходная папка."""
        self.frame_files = tk.LabelFrame(self.left_inner, text=i18n.tr("Файлы"))
        self.frame_files.pack(pady=(6, 0), fill=tk.X)

        files_inner = tk.Frame(self.frame_files)
        files_inner.pack(fill=tk.X, padx=5, pady=5)

        # Левая часть — входные файлы (фиксированная ширина)
        files_left = tk.Frame(files_inner)
        files_left.pack(side=tk.LEFT)

        self.label_files = tk.Label(files_left, text=i18n.tr("Входные файлы:"))
        self.label_files.pack(anchor=tk.W)

        self.listbox_files = tk.Listbox(files_left, height=3, width=22)
        self.listbox_files.pack(fill=tk.X, padx=5)
        self.listbox_files.bind('<<ListboxSelect>>', self.on_file_select)

        # подсказка, пока файлы не выбраны (скрывается при выборе)
        self.files_hint_label = tk.Label(
            files_left,
            text=i18n.tr("Выберите файлы с тренировкой\n(поддерживаются .MTS, .MP4, .AVI)"),
            fg='#888888', justify=tk.LEFT, font=('Arial', 8))
        self.files_hint_label.pack(fill=tk.X, padx=5)

        self.button_select_files = tk.Button(files_left, text=i18n.tr("Выбрать файлы"), command=self.select_files)
        self.button_select_files.pack(fill=tk.X, padx=5, pady=5)
        self._attach_tooltip(self.button_select_files,
                             i18n.tr("Выбрать видеофайлы тренировки (.MTS, .MP4, .AVI).\n"
                                     "Можно выбирать прямо с флешки, без копирования."))

        # Правая часть — выходная папка
        files_right = tk.Frame(files_inner)
        files_right.pack(side=tk.LEFT, padx=(10, 0))

        self.label_output = tk.Label(files_right, text=i18n.tr("Выходная папка:"))
        self.label_output.pack(anchor=tk.W)

        # Имя рабочей папки (только чтение) + кнопка открытия в той же строке
        entry_row = tk.Frame(files_right)
        entry_row.pack(fill=tk.X, padx=5, pady=2)

        self.entry_output = tk.Entry(entry_row, width=11, state='readonly', justify='center')
        self.entry_output.pack(side=tk.LEFT)
        self.entry_output.config(state='normal')
        self.entry_output.insert(0, os.path.basename(self.output_folder))
        self.entry_output.config(state='readonly')

        self.button_open_output = tk.Button(entry_row, text=i18n.tr("Открыть"), command=self.open_output_folder)
        self.button_open_output.pack(side=tk.LEFT, padx=(5, 0))
        self._attach_tooltip(self.button_open_output,
                             i18n.tr("Открыть текущую рабочую папку в проводнике"))

        output_btn_inner = tk.Frame(files_right)
        output_btn_inner.pack(fill=tk.X, padx=5, pady=5)

        self.button_day_folder = tk.Button(output_btn_inner, text="📅",
                                           command=self.choose_day_folder)
        self.button_day_folder.pack(side=tk.LEFT, padx=2)
        self._attach_tooltip(self.button_day_folder,
                             i18n.tr("Выбрать/создать папку дня (дата - часть имени).\n"
                                     "Для каждой тренировки - своя папка."))

        # Быстрый выбор существующей папки из ~/Desktop/FreestyleParser:
        # меню-попап (закрывается после выбора, фокус не держит, колесо
        # мыши папку случайно не переключит - в отличие от комбобокса)
        self.button_folder_list = tk.Button(output_btn_inner, text="📂",
                                            command=self._show_folders_menu)
        self.button_folder_list.pack(side=tk.LEFT, padx=2)
        self._attach_tooltip(self.button_folder_list,
                             i18n.tr("Список папок в FreestyleParser на рабочем столе,\n"
                                     "новые сверху. Выбор - сразу открыть папку."))

        self.button_change_output = tk.Button(output_btn_inner, text=i18n.tr("Изменить"), command=self.change_output_folder)
        self.button_change_output.pack(side=tk.LEFT, padx=2)
        self._attach_tooltip(self.button_change_output,
                             i18n.tr("Выбрать произвольную рабочую папку"))

        # Индикатор состояния рабочей папки
        self.folder_status_label = tk.Label(files_right, text="", anchor=tk.W)
        self.folder_status_label.pack(fill=tk.X, padx=5)

    # === Блок «Файлы»: выбранные исходники дня ===

    def _set_selected_files(self, files):
        """Единая точка установки списка файлов: натуральная сортировка
        (иначе порядок кликов в диалоге/порядок в yaml непредсказуем)
        + перерисовка списка."""
        self.selected_files = sorted([f for f in files if isinstance(f, str)],
                                     key=natural_key)
        self._render_file_list()
        self._refresh_strategy_values()
        self._update_strategy_hint()

    def _restore_selected_files(self):
        """Восстанавливает выбор файлов этого дня (processing.yaml в папке дня):
        недоделанная работа видна сразу; отсутствующие файлы - красным."""
        try:
            with open(self.processing_config_file, "r", encoding="utf-8") as fh:
                config = yaml.safe_load(fh) or {}
            files = (config.get('processing-config') or {}).get('selected_files') or []
        except Exception:
            files = []
        self._set_selected_files(files)
        if not self.selected_files:
            self.current_video_for_roi = None
            return
        existing = [f for f in self.selected_files if os.path.exists(f)]
        if existing:
            try:
                self.current_video_for_roi = existing[0]
                self.create_canvas_from_video(existing[0])
                factor = detect_slowmo_factor(existing[0])
                self._set_slowmo_ui(factor)
            except Exception as e:
                self.log(i18n.tr("Не удалось восстановить предпросмотр: {err}", err=e), logging.WARNING)
        missing = len(self.selected_files) - len(existing)
        self.log(i18n.tr("Восстановлен выбор файлов: {n}", n=len(self.selected_files))
                 + (i18n.tr(" (нет на диске: {missing} - отмечены красным)", missing=missing) if missing else ""))

    def _render_file_list(self):
        """Список выбранных файлов с отметками состояния:
        отсутствует на диске - красным с суффиксом; в папке с частичной
        работой (есть отметки/кандидаты/сегменты) необработанные файлы -
        красным. В чистой папке ничего не краснеет."""
        if not hasattr(self, 'listbox_files'):
            return
        self.listbox_files.delete(0, tk.END)
        if hasattr(self, 'files_hint_label'):
            self.files_hint_label.pack_forget() if self.selected_files \
                else self.files_hint_label.pack(fill=tk.X, padx=5)
        folder_ready = os.path.isdir(self.output_folder)
        partial_work = folder_ready and self._folder_has_work()
        processed = self._load_processed()
        for i, f in enumerate(self.selected_files):
            base = os.path.basename(f)
            exists = os.path.exists(f)
            self.listbox_files.insert(tk.END,
                                      base + ('' if exists else i18n.tr('  (нет файла)')))
            if not exists or (partial_work
                              and processed_mark(processed, f) is None
                              and not self._file_is_done(base)):
                self.listbox_files.itemconfig(i, fg='#d32f2f')
        self._apply_sources_state()

    # === Наличие исходников на диске (флешка подключена / нет) ===

    def _sources_state(self):
        """('none' | 'missing' | 'partial' | 'ok', нет на диске, всего).
        none - файлы не выбраны (первичная обработка), missing - выбраны,
        но ни одного нет (флешка не подключена / исходники удалены)."""
        return sources_state(self.selected_files)

    def _available_sources(self):
        """Выбранные исходники, которые реально есть на диске."""
        return available_sources(self.selected_files)

    def _skip_missing_source(self, video_path, file_index):
        """True (и запись в лог), если исходника нет на диске - файл
        пропускается, остальные обрабатываются."""
        if os.path.exists(video_path):
            return False
        self.log(i18n.tr("[{i}/{n}] {file}: файла нет на диске - пропускаю",
                         i=file_index + 1, n=len(self.selected_files),
                         file=os.path.basename(video_path)), logging.WARNING)
        return True

    def _poll_sources(self):
        """Раз в ~3с: появились/пропали исходники (воткнули/вынули флешку) -
        перерисовать список файлов и состояние блоков без перезапуска."""
        now = time.time()
        if now - getattr(self, '_sources_poll_t', 0.0) < 3.0:
            return
        self._sources_poll_t = now
        sig = tuple(os.path.exists(f) for f in self.selected_files
                    if isinstance(f, str))
        if sig == getattr(self, '_sources_sig', None):
            return
        first = not hasattr(self, '_sources_sig')
        self._sources_sig = sig
        if first:
            return
        avail = self._available_sources()
        cur = getattr(self, 'current_video_for_roi', None)
        if avail and (not cur or not os.path.exists(cur)):
            self.current_video_for_roi = avail[0]
        self._render_file_list()
        self.update_cut_button_state()
        self.need_update_attempts = True

    def _folder_has_work(self):
        """Есть ли в папке следы обработки (значит, недоделанные файлы -
        это именно недоделка, а не чистый лист)."""
        if self.candidates or self.athlete_segments:
            return True
        return bool(self._load_processed())

    def _file_is_done(self, base):
        """Из файла уже есть результаты в этой папке: кандидаты или
        сегменты атлетов (отметки processed.yaml проверяет вызывающий -
        _render_file_list)."""
        for c in self.candidates:
            if os.path.basename(str(c.get('file', ''))) == base:
                return True
        for s in self.athlete_segments:
            if os.path.basename(str(s.get('file', ''))) == base:
                return True
        return False

    # === Отметки обработанных файлов (папка дня, processed.yaml) ===

    def _processed_file(self):
        return processed_path(self.output_folder)

    def _load_processed(self):
        """{ключ исходника: {'strategy', 'when'}} - что уже обработано
        в текущей папке (любой стратегией); ключ - processed_key."""
        return load_processed(self._processed_file())

    def _clear_processed_marks(self):
        """Снимает отметки processed.yaml для выбранных файлов
        («Начать заново»: прогон должен пройти по всем файлам с нуля)."""
        data = self._load_processed()
        changed = False
        for f in self.selected_files:
            if drop_processed_marks(data, f):
                changed = True
        if not changed:
            return
        try:
            tmp = self._processed_file() + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as fh:
                yaml.dump(data, fh, allow_unicode=True)
            os.replace(tmp, self._processed_file())
        except Exception as e:
            self.log(i18n.tr("Не удалось очистить отметки processed.yaml: {err}", err=e),
                     logging.WARNING)

    def _mark_processed(self, video_path, strategy):
        """Отмечает исходник обработанным (после успешного прогона файла).
        Атомарная запись: обрыв питания не оставит битый yaml.
        Ключ - «имя|размер»; старая запись по имени не трогается (она
        может относиться к одноимённому файлу с другой карты)."""
        # файл пропал сразу после прогона (вынули флешку) - размер не
        # узнать, отметка по одному имени (как в старом формате)
        key = processed_key(video_path) or os.path.basename(video_path)
        data = self._load_processed()
        data[key] = {
            'strategy': strategy,
            'when': datetime.datetime.now().isoformat(timespec='seconds')}
        try:
            tmp = self._processed_file() + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as fh:
                yaml.dump(data, fh, allow_unicode=True)
            os.replace(tmp, self._processed_file())
        except Exception as e:
            self.log(i18n.tr("Не удалось записать отметку обработки: {err}", err=e), logging.WARNING)
        self.need_update_files = True

    # === Рабочая папка (папка дня) ===

    def _set_output_folder(self, folder, log_message=None):
        """Переключает рабочую папку: UI, состояние, настройки"""
        self.output_folder = folder
        self.entry_output.config(state='normal')
        self.entry_output.delete(0, tk.END)
        self.entry_output.insert(0, os.path.basename(folder))
        self.entry_output.config(state='readonly')
        # запоминаем для следующего запуска (читает __init__ в app.py)
        self.settings.setdefault('ui', {})['last_output_folder'] = folder
        self._save_settings()
        self.on_output_folder_changed()
        self.log(log_message or i18n.tr("Рабочая папка: {folder}", folder=folder))

    def update_folder_status(self):
        """Показывает состояние рабочей папки: создана или нет"""
        if not hasattr(self, 'folder_status_label'):
            return
        if os.path.isdir(self.output_folder):
            self.folder_status_label.config(text=i18n.tr("✓ папка создана"), fg="#2e7d32")
            self.entry_output.config(bg='white')
        elif self.selected_files:
            # файлы уже выбраны - папка будет создана при сохранении конфига/обработке
            self.folder_status_label.config(
                text=i18n.tr("⏳ папка дня будет создана при запуске обработки"), fg="#ef6c00")
            self.entry_output.config(bg='#fff3e0')
        else:
            self.folder_status_label.config(
                text=i18n.tr("✗ папка не создана — выберите 📅 день или папку"), fg="#c62828")
            self.entry_output.config(bg='#ffdddd')

    def choose_day_folder(self):
        """Выбор папки дня через календарь: ~/Desktop/FreestyleParser/YYYY-MM-DD"""
        dialog = DatePicker(self.root, datetime.date.today(),
                            marked_dates=self._dates_with_attempts())
        self.root.wait_window(dialog)
        d = dialog.result
        if d is None:
            return
        folder = os.path.expanduser(f"~/Desktop/FreestyleParser/{d.isoformat()}")
        self._set_output_folder(folder, i18n.tr("Рабочая папка дня: {folder}", folder=folder))

    def _list_base_folders(self):
        """Подпапки ~/Desktop/FreestyleParser для выпадающего списка:
        папки дней (YYYY-MM-DD...) - от новых к старым, прочие - после
        них по алфавиту. Скрытые (.xxx) пропускаются."""
        return list_day_folders(base_folder())

    def _show_folders_menu(self):
        """Попап-меню с папками под кнопкой 📂; текущая папка отмечена.
        Список читается при каждом открытии - новые папки видны сразу."""
        names = self._list_base_folders()
        base = base_folder()
        menu = tk.Menu(self.root, tearoff=0)
        if not names:
            menu.add_command(label=i18n.tr("Папок пока нет"), state='disabled')
        cur = os.path.normpath(self.output_folder)
        for name in names:
            folder = os.path.join(base, name)
            mark = "✓ " if os.path.normpath(folder) == cur else "    "
            menu.add_command(label=mark + name,
                             command=lambda f=folder: self._choose_listed_folder(f))
        btn = self.button_folder_list
        try:
            menu.tk_popup(btn.winfo_rootx(), btn.winfo_rooty() + btn.winfo_height())
        finally:
            menu.grab_release()

    def _choose_listed_folder(self, folder):
        if os.path.normpath(folder) == os.path.normpath(self.output_folder):
            return
        self._set_output_folder(folder, i18n.tr("Рабочая папка из списка: {folder}", folder=folder))

    def _dates_with_attempts(self):
        """Дни (для календаря), за которые есть папки дня:
        ~/Desktop/FreestyleParser/YYYY-MM-DD. Папка может содержать что
        угодно (попытки, кандидаты, исходники) - важен сам факт."""
        return day_folder_dates(base_folder())

    # === Обработчики UI блока «Файлы» ===

    def _is_source_video(self, path):
        """True, если path - один из выбранных исходников (без учета регистра:
        на кейс-независимых ФС 0001.mp4 и 0001.MP4 - один и тот же файл)."""
        return is_same_file_in(path, self.selected_files)

    def on_file_select(self, event):
        """Обработчик выбора файла в списке"""
        selection = self.listbox_files.curselection()
        if selection:
            index = selection[0]
            if 0 <= index < len(self.selected_files):
                if not os.path.exists(self.selected_files[index]):
                    return  # нет на диске - кадр не взять, остаётся canvas.jpg
                self.current_video_for_roi = self.selected_files[index]
                self.create_canvas_from_video(self.current_video_for_roi)

    def select_files(self):
        initial_dir = find_default_video_folder()
        files = filedialog.askopenfilenames(
            title=i18n.tr("Выберите видеофайлы"),
            filetypes=[("Video Files", "*.MTS *.MP4 *.AVI")],
            initialdir=initial_dir)
        if not files:
            return
        # порядок диалога непредсказуем (порядок кликов) - сортируем натурально,
        # иначе скан может начаться не с первого файла
        self._set_selected_files(files)
        self.save_processing_config()
        self.update_folder_status()

        # Устанавливаем первое видео как текущее для ROI
        if self.selected_files:
            self.current_video_for_roi = self.selected_files[0]
            self.create_canvas_from_video(self.current_video_for_roi)

            # Пытаемся автоматически определить слоумо по метаданным
            # (для Panasonic GH4 VFR метаданных нет - тогда вручную чекбоксом)
            factor = detect_slowmo_factor(self.selected_files[0])
            self._set_slowmo_ui(factor)
            if factor > 1:
                self.log(i18n.tr("Обнаружено слоумо-видео (замедление 1/{factor}) - включён режим слоумо", factor=factor))
            else:
                self.log(i18n.tr("Слоумо по метаданным не обнаружено. Если это слоумо 96 к/с (GH4) - "
                                 "включите галочку \"Слоумо\" вручную"))

    def change_output_folder(self):
        """Выбор произвольной рабочей папки через стандартный диалог ОС"""
        initial = self.output_folder if os.path.isdir(self.output_folder) \
            else base_folder()
        folder = filedialog.askdirectory(initialdir=initial)
        if folder:
            self._set_output_folder(folder, i18n.tr("Выбрана произвольная папка: {folder}", folder=folder))

    def open_output_folder(self):
        folder = self.output_folder
        if os.path.exists(folder):
            if sys.platform == "darwin":
                subprocess.Popen(["open", folder])
            elif sys.platform == "win32":
                os.startfile(folder)
            else:
                subprocess.Popen(["xdg-open", folder])
        else:
            messagebox.showerror(i18n.tr("Ошибка"), i18n.tr("Папка не найдена."))

    def on_output_folder_changed(self):
        """Переключение рабочей папки дня: состояние дня (processing.yaml,
        кандидаты, атрибуция, рейтинги, лог) из новой папки + перерисовка."""
        self.processing_config_file = os.path.join(self.output_folder, "processing.yaml")
        self.candidates_file = os.path.join(self.output_folder, "candidates.yaml")
        # Создаем выходную папку, если её нет
        if not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder, exist_ok=True)

        # Новая папка без processing.yaml - чистый лист: ROI и выбор файлов
        # из предыдущей папки дня не переносим (камера/расстановка могли
        # измениться, исходники относятся к другому дню)
        fresh_folder = not os.path.exists(self.processing_config_file)
        if fresh_folder:
            self.roi = None
            self._set_selected_files([])
            self.current_video_for_roi = None
        self.load_processing_config()
        # Настраиваем логгер
        if not self.logger:
            self.setup_logger()
        # лог дня (processing.log) - в текущую папку дня
        if os.path.isdir(self.output_folder):
            self._redirect_day_log()

        # Загружаем кандидатов ручного режима
        self.load_candidates()
        self.update_cut_button_state()

        # Перезагружаем маппинг из новой папки
        self.load_athlete_mapping()
        self._load_assignments()
        self._load_segments()
        
        # Загружаем рейтинги
        self.load_ratings()
        # атлеты 2.x: однократный перенос mapping.yaml -> athletes.yaml
        self._athletes_filter = ('all',)
        self._athletes_migrate_day()

        # Обновляем интерфейс
        self.update_athlete_list()
        self.update_attempt_thumbnails()
        self.update_folder_status()
        self._render_file_list()
        # Показываем canvas и сохранённый ROI новой рабочей папки
        self.refresh_canvas_from_folder()
        # «Обработать»/«Продолжить» - по точке продолжения новой папки
        self.update_process_button_state()
