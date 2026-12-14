"""Сетка плиток попыток (правая панель «Попытки»): построение панели
(счётчик, экспорт, фильтры 👍/👎, выбрать/снять, удалить), динамическое
число колонок, ленивая отрисовка плиток по мере прокрутки, кэш превью и
их фоновая догенерация, выделение, рейтинги и фильтры, экспорт, удаление,
навигация плеера по плиткам. Вынесено из app.py без изменения поведения.

Методы приложения - в AttemptsGridMixin (FreestyleParserApp наследует
его). Mixin опирается на атрибуты и методы приложения: output_folder,
attempts_canvas/attempts_scrollable_frame, selected_attempts,
attempt_checkboxes, attempt_ratings, active_rating_filters, filter_var,
log, _attach_tooltip, _start_worker, _after_worker_ui, processing и др.

Блоки под сеткой - кандидаты ручного режима и сегменты скана
(_render_pending_candidates, _render_scan_segments) -
в scan_marks.py; атрибуция атлетов на плитке (_tile_sims, _build_attr_row,
_attribution_tip, drag-n-drop на атлета, контекстное меню привязки)
остаётся в app.py: здесь только их вызовы.
"""

import logging
import os
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import yaml
from PIL import Image, ImageTk

import i18n
from player import VideoPreviewPopup


class AttemptsGridMixin:
    """Сетка плиток попыток панели «Попытки» (см. docstring модуля)."""

    TILE_W, TILE_H = 200, 150   # размер превью-плитки
    COL_PAD = 5                 # padx плитки в grid
    OVERLAY_FRAC = 0.15         # допустимый оверлей крайней плитки за край

    # === Панель «Попытки» ===

    def _build_attempts_panel(self):
        """Панель «Попытки» правого блока: строка действий и канвас сетки
        (код из setup_ui)."""
        self.frame_attempts = tk.LabelFrame(self.right_frame, text=i18n.tr("Попытки"))
        # stretch=always: вся лишняя ширина окна - сетке попыток
        self.right_frame.add(self.frame_attempts, width=950, stretch="always")

        # Область действий
        self.actions_frame = tk.Frame(self.frame_attempts)
        self.actions_frame.pack(fill=tk.X, padx=5, pady=5)

        # Счетчик выбранных попыток
        self.selected_count_label = tk.Label(self.actions_frame, text=i18n.tr("Выбрано: 0"))
        self.selected_count_label.pack(side=tk.LEFT, padx=5)

        # Экспорт выбранных попыток (видео + превью) в стороннюю папку
        self.export_button = tk.Button(self.actions_frame, text=i18n.tr("Экспорт в..."),
                                       state=tk.DISABLED,
                                       command=self.export_selected_attempts)
        self.export_button.pack(side=tk.LEFT, padx=5)
        self._attach_tooltip(self.export_button,
                             i18n.tr("Скопировать выбранные попытки (видео + превью)\n"
                                     "в стороннюю папку"))

        # Фильтры по меткам
        self.rating_filters_frame = tk.Frame(self.actions_frame)
        self.rating_filters_frame.pack(side=tk.LEFT, padx=20)

        # Кнопка фильтра "палец вверх"
        self.filter_up_button = tk.Button(self.rating_filters_frame, text="👍", 
                                        command=lambda: self.toggle_rating_filter("up"),
                                        font=('Arial', 11, 'normal'), bd=2, width=3, height=1)
        self.filter_up_button.pack(side=tk.LEFT, padx=2)
        self._attach_tooltip(self.filter_up_button,
                             i18n.tr("Показывать только попытки с 👍"))

        # Кнопка фильтра "палец вниз"
        self.filter_down_button = tk.Button(self.rating_filters_frame, text="👎",
                                          command=lambda: self.toggle_rating_filter("down"),
                                          font=('Arial', 11, 'normal'), bd=2, width=3, height=1)
        self.filter_down_button.pack(side=tk.LEFT, padx=2)
        self._attach_tooltip(self.filter_down_button,
                             i18n.tr("Показывать только попытки с 👎"))

        # Кнопка "Выбрать все"
        self.select_all_button = tk.Button(self.actions_frame, text=i18n.tr("Выбрать все"), command=self.select_all_attempts)
        self.select_all_button.pack(side=tk.RIGHT, padx=5)
        self._attach_tooltip(self.select_all_button,
                             i18n.tr("Отметить все видимые (по текущему фильтру) попытки"))

        # Кнопка "Снять выделение"
        self.deselect_all_button = tk.Button(self.actions_frame, text=i18n.tr("Снять выделение"), command=self.deselect_all_attempts)
        self.deselect_all_button.pack(side=tk.RIGHT, padx=5)
        self._attach_tooltip(self.deselect_all_button, i18n.tr("Снять все галочки"))

        # Кнопка удаления
        self.delete_button = tk.Button(self.actions_frame, text=i18n.tr("🗑️ Удалить"), command=self.delete_selected_attempts)
        self.delete_button.pack(side=tk.RIGHT, padx=5)
        self._attach_tooltip(self.delete_button,
                             i18n.tr("Удалить выбранные попытки\n(видео и превью-файлы)"))

        # Фильтры по атлетам (2.x, при «Узнавать атлетов»)
        self._build_athletes_filter_bar()

        # Кнопка нарезки выбранных кандидатов создаётся в заголовке блока
        # разметок (рядом с ☑/☐/🧹) при отрисовке сетки - см. _make_cut_button.

        # Создаем canvas и scrollbar для попыток
        self.attempts_canvas = tk.Canvas(self.frame_attempts)
        self.attempts_scrollbar = ttk.Scrollbar(self.frame_attempts, orient="vertical", command=self.attempts_canvas.yview)
        self.attempts_scrollable_frame = tk.Frame(self.attempts_canvas)

        self.attempts_scrollable_frame.bind(
            "<Configure>",
            lambda e: self.attempts_canvas.configure(scrollregion=self.attempts_canvas.bbox("all"))
        )

        self._attempts_win = self.attempts_canvas.create_window(
            (0, 0), window=self.attempts_scrollable_frame, anchor="nw")
        self.attempts_canvas.configure(yscrollcommand=self._on_attempts_yscroll)
        # динамическое число колонок: пересчёт по ширине канваса
        # (ресайз окна, таскание sash, скрытие/показ атлетов - всё
        # приходит сюда как <Configure>)
        self._attempts_cols_current = 4
        self._attempts_relayout_job = None
        self.attempts_canvas.bind("<Configure>", self._on_attempts_canvas_configure)

        # Размещаем canvas и scrollbar
        self.attempts_canvas.pack(side="left", fill="both", expand=True)
        self.attempts_scrollbar.pack(side="right", fill="y")

    # === Динамическая сетка и ленивая отрисовка плиток ===

    def _attempts_cols(self):
        """Число колонок сетки по доступной ширине канваса.
        Целые колонки, плюс одна «наполовину влезающая», если её оверлей
        за правый край не превышает OVERLAY_FRAC ширины плитки: небольшой
        срез крайней попытки лучше пустого места, а масштабирование
        превьюшек под ширину колонки заметно дороже по CPU."""
        avail = max(0, self.attempts_canvas.winfo_width() - 20)  # минус скроллбар/запас
        per = self.TILE_W + 2 * self.COL_PAD
        cols = avail // per
        if (cols + 1) * per - avail <= self.OVERLAY_FRAC * self.TILE_W:
            cols += 1
        return max(1, cols)

    def _on_attempts_canvas_configure(self, event):
        # внутренний фрейм - на всю ширину канваса, чтобы сепараторы
        # и сетка не прижимались влево при широком окне
        self.attempts_canvas.itemconfigure(self._attempts_win, width=event.width)
        if self._attempts_relayout_job is not None:
            self.root.after_cancel(self._attempts_relayout_job)
        self._attempts_relayout_job = self.root.after(
            150, self._maybe_relayout_attempts)

    def _maybe_relayout_attempts(self):
        """Перерисовать сетку, только если изменилось число колонок."""
        self._attempts_relayout_job = None
        if not self.root.winfo_exists():
            return
        if self.attempts_canvas.winfo_width() <= 1:
            # окно ещё не отрисовано: стартовое значение (4) не трогаем,
            # реальную ширину даст первый <Configure> при маппинге
            return
        cols = self._attempts_cols()
        if cols != self._attempts_cols_current:
            self._attempts_cols_current = cols
            self.update_attempt_thumbnails()

    def update_attempt_thumbnails(self):
        """Обновляет превью попыток. Фото кэшируются (path+mtime) - повторная
        перерисовка сетки не ресайзит 4K-jpg заново; отсутствующие превью
        генерируются в фоне (ffmpeg-сик по большому MTS - секунды, нельзя
        на UI-потоке, иначе окно «зависает»)."""
        # видимая область (пиксели канвы): плитки рисуются до её низа с
        # запасом, позиция прокрутки при перерисовке сохраняется
        top_px = self.attempts_canvas.canvasy(0)
        view_h = self.attempts_canvas.winfo_height()
        # колонки по фактической ширине канваса (не ждём события resize)
        if self.attempts_canvas.winfo_width() > 1:
            self._attempts_cols_current = self._attempts_cols()
        # Очищаем текущие превью
        for widget in self.attempts_scrollable_frame.winfo_children():
            widget.destroy()
        self._attempt_labels = {}
        self._attempt_attr_frames = {}
        self._rating_buttons = {}

        # атлеты дня (2.x): привязки athletes.yaml и строка фильтров
        self._tiles_day = None
        if self._athletes_on() and self.output_folder and os.path.isdir(self.output_folder):
            try:
                self._tiles_day = self._load_day_athletes()
                all_names = sorted(f for f in os.listdir(self.output_folder)
                                   if f.endswith('.mp4'))
                self._render_athletes_filter_bar(all_names, self._tiles_day)
            except Exception as e:
                self.log(i18n.tr("Ошибка подписи атлета: {err}", err=e), logging.WARNING)
        else:
            self._render_athletes_filter_bar([], None)

        # Получаем отфильтрованные попытки
        filtered_files = self.get_filtered_attempts()
        attempts = [os.path.basename(f) for f in filtered_files]

        # Очищаем выбранные попытки, которые больше не существуют
        self.selected_attempts = {attempt for attempt in self.selected_attempts if attempt in attempts}

        # Очищаем словарь чекбоксов
        self.attempt_checkboxes.clear()

        # Обновляем счетчик
        self._update_selected_count()

        # Сортируем попытки по имени
        attempts.sort()

        # фоновая догенерация отсутствующих превью
        missing = [a for a in attempts
                   if not os.path.exists(os.path.join(
                       self.output_folder, f"{os.path.splitext(a)[0]}.jpg"))]
        if missing and not getattr(self, '_thumb_gen_running', False):
            self._thumb_gen_running = True
            threading.Thread(target=self._generate_missing_thumbs,
                             args=(list(missing),), daemon=True).start()

        # Сетка плиток. BooleanVar'ы и рейтинги заводим на все попытки
        # сразу (навигация плеера, «выбрать все» работают до конца
        # отрисовки), а виджеты - только до видимой области с запасом,
        # остальные по мере прокрутки (_start_tile_render): окно не
        # замирает на секунды при открытии дня с сотнями попыток.
        max_cols = self._attempts_cols_current
        row, col = divmod(len(attempts), max_cols)  # позиция после сетки
        for attempt in attempts:
            self.attempt_checkboxes[attempt] = tk.BooleanVar(
                value=attempt in self.selected_attempts)
            if attempt not in self.attempt_ratings:
                self.attempt_ratings[attempt] = {'up': False, 'down': False}

        # контекст атрибуции - один раз на обновление; похожести считаются
        # лениво при создании плитки
        try:
            store = self._load_profile_store()
            banks = self._athlete_banks(store) if store else {}
        except Exception:
            store, banks = {}, {}
        self._start_tile_render(attempts, max_cols, top_px, view_h,
                                lambda a, r, c: self._make_attempt_tile(
                                    a, r, c, store, banks))

        # блоки под сеткой (кандидаты, сегменты скана) - каждый
        # начинается со следующего свободного ряда
        # лента «Атлеты дня» (2.x) - над разметками, если включена
        ribbon_row = self._render_athletes_ribbon(row + 1, max_cols)
        pending, next_row = self._render_pending_candidates(ribbon_row, max_cols)
        segs = self._render_scan_segments(next_row, max_cols)

        # подсказка для пустой панели: ни попыток, ни кандидатов, ни сегментов
        if not attempts and not pending and not segs:
            hint = tk.Label(self.attempts_scrollable_frame,
                            text=i18n.tr("Здесь появятся попытки после обработки\n"
                                         "Выберите файлы, нарисуйте область интереса "
                                         "и нажмите «Обработать»"),
                            fg='#888888', justify=tk.CENTER,
                            font=('Arial', 10))
            hint.grid(row=0, column=0, columnspan=max_cols, pady=30)

    def _make_attempt_tile(self, attempt, row, col, store, banks):
        """Одна плитка нарезанной попытки в сетке (row, col)."""
        # Создаем фрейм для превью
        frame = tk.Frame(self.attempts_scrollable_frame)
        frame.grid(row=row, column=col, padx=5, pady=5)

        # Превью: отсутствующие догенерирует фоновый поток (ffmpeg на
        # UI-потоке подвешивал окно), плитка пока с заглушкой
        thumbnail_path = os.path.join(self.output_folder, f"{os.path.splitext(attempt)[0]}.jpg")

        photo = None
        if os.path.exists(thumbnail_path):
            try:
                photo = self._thumb_photo(thumbnail_path)
            except Exception:
                photo = None
        try:

            # Создаем метку с изображением
            if photo is not None:
                label = tk.Label(frame, image=photo)
            else:
                label = tk.Label(frame, image=self._blank_tile_photo())
            label.image = photo  # Сохраняем ссылку
            label.pack()

            # Создаем фрейм для имени файла и чекбокса
            name_frame = tk.Frame(frame)
            name_frame.pack()

            # Создаем чекбокс (BooleanVar заведён на все попытки заранее)
            var = self.attempt_checkboxes[attempt]
            checkbox = tk.Checkbutton(name_frame, variable=var, 
                                    command=lambda a=attempt, v=var: self.on_attempt_checkbox_change(a, v))
            checkbox.pack(side=tk.LEFT, padx=(0, 5))
                
            # Добавляем имя файла
            name_label = tk.Label(name_frame, text=os.path.basename(attempt))
            name_label.pack(side=tk.LEFT)

            # Добавляем кнопки рейтинга
            rating_frame = tk.Frame(name_frame)
            rating_frame.pack(side=tk.RIGHT, padx=(10, 0))

            # Кнопка "палец вверх"
            up_button = tk.Button(rating_frame, text="👍", width=3, height=1,
                               command=lambda a=attempt: self.toggle_attempt_rating(a, "up"),
                               font=('Arial', 9, 'normal'), bd=1)
            up_button.pack(side=tk.LEFT, padx=1)
                
            # Кнопка "палец вниз"
            down_button = tk.Button(rating_frame, text="👎", width=3, height=1,
                                 command=lambda a=attempt: self.toggle_attempt_rating(a, "down"),
                                 font=('Arial', 9, 'normal'), bd=1)
            down_button.pack(side=tk.LEFT, padx=1)

            # Обновляем стиль кнопок в зависимости от текущего состояния
            self._rating_buttons[attempt] = (up_button, down_button)
            self.update_rating_button_style(up_button, down_button, self.attempt_ratings[attempt])

            # Добавляем обработчики событий
            label.bind('<Double-Button-1>', lambda e, a=attempt: self.on_attempt_double_click(e, a))

            self._attempt_labels[attempt] = label
            if getattr(self, '_tiles_day', None) is not None:
                # 2.x: ярлык атлета из athletes.yaml дня
                self._build_tile_athlete(frame, attempt, self._tiles_day, store)
                return
            label.bind('<Button-1>', lambda e, a=attempt: self.on_attempt_drag_start(e, a))
            # Статус атрибуции: подтверждено / авто / нет + быстрые действия
            assigned_athlete = next((ath for ath, files in self.athlete_mapping.items()
                                     if attempt in files), None)
            srt = self._tile_sims(attempt, store, banks)
            self._build_attr_row(frame, attempt, srt)

            # tooltip: кандидаты атрибуции с процентами
            tip = self._attribution_tip(attempt, assigned_athlete, srt)
            if tip:
                self._bind_tooltip(label, tip)
            label.bind('<ButtonRelease-1>', lambda e, a=attempt: self.on_attempt_drag_end(e, a))

            # Добавляем контекстное меню
            label.bind('<Button-3>', lambda e, a=attempt: self.show_attempt_context_menu(e, a))

        except Exception as e:
            self.log(i18n.tr("Ошибка при создании превью для {attempt}: {err}", attempt=attempt, err=str(e)))

    def _blank_tile_photo(self):
        """Пустая картинка размера плитки: заглушка, пока превью генерируется
        (Label с image задаёт размер в пикселях, а не в символах)."""
        photo = getattr(self, '_blank_tile', None)
        if photo is None:
            photo = self._blank_tile = tk.PhotoImage(width=self.TILE_W,
                                                     height=self.TILE_H)
        return photo

    def _start_tile_render(self, attempts, max_cols, top_px, view_h, make):
        """Ленивая отрисовка плиток: виджеты создаются для рядов с начала
        сетки до видимой области плюс запас в несколько экранов, остальные - по мере
        прокрутки (_render_visible_tiles из yscrollcommand), как лента.
        Tk на macOS тратит время пропорционально высоте внутреннего фрейма
        канвы: сетка из сотен попыток раньше подвешивала окно на 3+ секунды
        при открытии дня и при каждой перерисовке сетки. Ряды рисуются
        сплошняком сверху (без «дыр»), поэтому позиция прокрутки при
        перерисовке сохраняется."""
        self._tiles_gen = getattr(self, '_tiles_gen', 0) + 1
        gen = self._tiles_gen
        self._tile_make = make
        self._tile_pending = pending = {}
        for i, a in enumerate(attempts):
            pending.setdefault(i // max_cols, []).append((a, i // max_cols, i % max_cols))
        if not attempts:
            return
        # высота ряда: оценка (прошлый замер или по размеру превью),
        # точная - по уже размещённой плитке
        self._tile_row_h = getattr(self, '_tile_row_h_last', 0) or self.TILE_H + 60
        self._render_visible_tiles(top_px, view_h)

        def measure(tries=0):
            # winfo_height, а не update_idletasks(): сразу после уничтожения
            # сотен старых плиток он на macOS уходит в секунды
            if gen != self._tiles_gen or not self._winfo_exists_safe():
                return
            tiles = [lbl.master for lbl in self._attempt_labels.values()
                     if lbl.winfo_exists() and lbl.master.winfo_ismapped()]
            tile_h = tiles[0].winfo_height() if tiles else 0
            if tile_h <= 1:
                if tries < 50:  # геометрия ещё не посчитана - чуть позже
                    self.root.after(20, measure, tries + 1)
                return
            row_h = tile_h + 10  # pady=5 сверху и снизу
            if row_h != self._tile_row_h:
                self._tile_row_h = self._tile_row_h_last = row_h
                self._render_visible_tiles()

        self.root.after_idle(measure)

    def _render_visible_tiles(self, top_px=None, view_h=None):
        """Дорисовывает плитки от начала сетки до низа видимой области
        плюс запас в несколько экранов (прокрутка идёт по готовым плиткам)."""
        self._tile_render_job = None
        pending = getattr(self, '_tile_pending', None)
        row_h = getattr(self, '_tile_row_h', 0)
        if not pending or not row_h:
            return
        if top_px is None:
            top_px = self.attempts_canvas.canvasy(0)
            view_h = self.attempts_canvas.winfo_height()
        view_h = max(view_h or 0, row_h)
        top_px = max(0.0, top_px)
        # гистерезис: дорисовываем, когда готового запаса меньше двух
        # экранов, и сразу с запасом в четыре - реже и крупнее порции
        # (у каждой порции есть фиксированная цена перекладки сетки)
        if pending and min(pending) * row_h > top_px + 2 * view_h:
            return
        last_row = int((top_px + 4 * view_h) // row_h)
        for r in sorted(r for r in pending if r <= last_row):
            for c in pending.pop(r):
                self._tile_make(*c)

    def _on_attempts_yscroll(self, first, last):
        """yscrollcommand канваса попыток: ползунок + дорисовка плиток,
        попавших в видимую область (не чаще раза за цикл событий)."""
        self.attempts_scrollbar.set(first, last)
        if getattr(self, '_tile_pending', None) and \
                not getattr(self, '_tile_render_job', None):
            self._tile_render_job = self.root.after_idle(self._render_visible_tiles)

    # === Превью плиток ===

    @staticmethod
    def _fit_photo(path, max_w, max_h):
        """PhotoImage превью, вписанного в max_w x max_h с сохранением
        пропорций (без растяжения: FHD/4K/вертикаль/4:3 выглядят как
        есть). draft() - JPEG декодируется сразу с уменьшением (4K в разы
        быстрее полного декода)."""
        with Image.open(path) as image:
            image.draft('RGB', (max_w, max_h))
            image = image.convert('RGB')
        image.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(image)

    def _thumb_photo(self, thumbnail_path):
        """PhotoImage плитки с кэшем (path -> mtime, фото): перерисовка сетки
        из ~100 плиток не ресайзит 4K-jpg заново (LANCZOS ~0.1-0.2с на плитку,
        раньше это замораживало UI при каждой привязке атлета)."""
        cache = getattr(self, '_thumb_photo_cache', None)
        if cache is None:
            cache = self._thumb_photo_cache = {}
        try:
            mtime = os.path.getmtime(thumbnail_path)
        except OSError:
            mtime = 0.0
        hit = cache.get(thumbnail_path)
        if hit and hit[0] == mtime:
            return hit[1]
        photo = self._fit_photo(thumbnail_path, self.TILE_W, self.TILE_H)
        cache[thumbnail_path] = (mtime, photo)
        # подрезаем кэш: держим только текущие пути
        if len(cache) > 400:
            live = {os.path.join(self.output_folder,
                                 f"{os.path.splitext(a)[0]}.jpg")
                    for a in self.attempt_checkboxes}
            for k in [k for k in cache if k not in live]:
                cache.pop(k, None)
        return photo

    def _generate_missing_thumbs(self, missing):
        """Фоновая догенерация превью попыток (ffmpeg), по одной; готово -
        перерисовка сетки в главном потоке."""
        for a in missing:
            if not self._winfo_exists_safe():
                break
            video = os.path.join(self.output_folder, a)
            thumb = os.path.join(self.output_folder,
                                 f"{os.path.splitext(a)[0]}.jpg")
            if not os.path.exists(thumb) and os.path.exists(video):
                self.generate_thumbnail(video, thumb)
        self._thumb_gen_running = False
        self.post_ui(self._refresh_after_thumbs)

    def _winfo_exists_safe(self):
        try:
            return bool(self.root.winfo_exists())
        except Exception:
            return False

    def _refresh_after_thumbs(self):
        """Перерисовка сетки после фоновой догенерации превью (главный поток)"""
        if self._winfo_exists_safe():
            self.update_attempt_thumbnails()

    # === Выделение ===

    def on_attempt_checkbox_change(self, attempt, var):
        """Обработчик изменения состояния чекбокса попытки"""
        if var.get():
            self.selected_attempts.add(attempt)
        else:
            self.selected_attempts.discard(attempt)
        
        # Обновляем счетчик
        self._update_selected_count()

    def _update_selected_count(self):
        """Счётчик выбранных попыток + суммарный размер файлов на диске."""
        total = 0
        for name in self.selected_attempts:
            try:
                total += os.path.getsize(os.path.join(self.output_folder, name))
            except OSError:
                pass
        if total >= 1024 ** 3:
            size = i18n.tr("{n:.1f} ГБ", n=total / 1024 ** 3)
        elif total >= 1024 ** 2:
            size = i18n.tr("{n:.0f} МБ", n=total / 1024 ** 2)
        else:
            size = i18n.tr("{n:.0f} КБ", n=total / 1024)
        self.selected_count_label.config(
            text=i18n.tr("Выбрано: {n} ({size})", n=len(self.selected_attempts), size=size))
        btn = getattr(self, 'export_button', None)
        if btn is not None:
            btn.config(state=tk.NORMAL if self.selected_attempts else tk.DISABLED)

    def select_all_attempts(self):
        """Выбирает все отображаемые попытки"""
        # Получаем отфильтрованные попытки
        filtered_files = self.get_filtered_attempts()
        attempts = [os.path.basename(f) for f in filtered_files]
        
        # Выбираем все попытки
        self.selected_attempts = set(attempts)
        
        # Обновляем чекбоксы
        for attempt, checkbox_var in self.attempt_checkboxes.items():
            if attempt in self.selected_attempts:
                checkbox_var.set(True)
        
        # Обновляем счетчик
        self._update_selected_count()

    def deselect_all_attempts(self):
        """Снимает выделение со всех попыток"""
        # Очищаем выбранные попытки
        self.selected_attempts.clear()
        
        # Обновляем чекбоксы
        for checkbox_var in self.attempt_checkboxes.values():
            checkbox_var.set(False)
        
        # Обновляем счетчик
        self._update_selected_count()

    # === Экспорт ===

    def _warn_if_busy(self):
        """Идёт обработка или другая фоновая задача (общий флаг processing):
        показывает предупреждение и возвращает True. Экспорт/удаление/
        регенерация превью в это время недопустимы: их воркер в конце
        сбрасывает processing (останавливая идущий прогон), а удаление
        сбрасывает точку продолжения. Поток прошлой задачи, ещё
        дорабатывающий после «Стоп», - тоже занятость."""
        if self.processing or self._worker_alive():
            messagebox.showinfo(i18n.tr("Информация"),
                                i18n.tr("Идёт обработка - дождитесь завершения."))
            return True
        return False

    def export_selected_attempts(self):
        """Кнопка 'Экспорт в...': выбор папки и копирование выбранных
        клипов (+ превью jpg) в воркере с прогрессом в логе."""
        if not self.selected_attempts:
            return
        if self._warn_if_busy():
            return
        dst = filedialog.askdirectory(title=i18n.tr("Куда экспортировать попытки"))
        if not dst:
            return
        names = sorted(self.selected_attempts)
        total = sum((os.path.getsize(os.path.join(self.output_folder, n))
                     for n in names
                     if os.path.exists(os.path.join(self.output_folder, n))), 0)
        size = i18n.tr("{n:.1f} ГБ", n=total / 1024 ** 3) if total >= 1024 ** 3 \
            else i18n.tr("{n:.0f} МБ", n=total / 1024 ** 2)
        if not messagebox.askyesno(
                i18n.tr("Экспорт"),
                i18n.tr("Скопировать {n} видео (+превью, {size}) в:\n{dst}?",
                        n=len(names), size=size, dst=dst)):
            return
        self._export_names = names
        self._export_dst = dst
        self.processing = True
        self._lock_run_buttons()
        self._start_worker(self._export_worker)

    def _export_worker(self):
        """Копирование выбранных попыток: mp4 + jpg в папку назначения."""
        names = getattr(self, '_export_names', [])
        dst = getattr(self, '_export_dst', None)
        try:
            if not names or not dst:
                return
            done = 0
            for i, name in enumerate(names):
                if not self.processing:
                    break
                src_mp4 = os.path.join(self.output_folder, name)
                try:
                    shutil.copy2(src_mp4, os.path.join(dst, name))
                    src_jpg = os.path.join(self.output_folder,
                                           os.path.splitext(name)[0] + '.jpg')
                    if os.path.exists(src_jpg):
                        shutil.copy2(src_jpg, os.path.join(dst, os.path.basename(src_jpg)))
                except Exception as e:
                    self.log(i18n.tr("  Ошибка копирования {file}: {err}", file=name, err=e), logging.ERROR)
                    continue
                done += 1
                self.log(i18n.tr("Экспорт {done}/{n}: {file}", done=done, n=len(names), file=name))
            self.log(i18n.tr("Экспорт завершён: {done} из {n} → {dst}",
                             done=done, n=len(names), dst=dst))
            if done:
                self._reveal_in_finder(dst)
        except Exception as e:
            self.log(i18n.tr("Ошибка экспорта: {err}", err=e), logging.ERROR)
        finally:
            self.processing = False
            self.post_ui(lambda: self._after_worker_ui(False))

    def _reveal_in_finder(self, path):
        """Открывает папку в системном файловом менеджере."""
        try:
            if sys.platform == 'darwin':
                subprocess.Popen(['open', path])
            elif os.name == 'nt':
                os.startfile(path)
            else:
                subprocess.Popen(['xdg-open', path])
        except Exception as e:
            self.log(i18n.tr("Не удалось открыть папку {path}: {err}", path=path, err=e), logging.WARNING)

    # === Удаление ===

    def _delete_attempt_files(self, names):
        """Фактическое удаление попыток: клипы, превью, маппинг, авто-привязки,
        рейтинги, профили. Без диалогов и пересборки UI. Возвращает число
        реально удалённых попыток (исходники и ошибки - пропуск)."""
        changed_assign = False
        deleted = 0
        for attempt in names:
            video_path = os.path.join(self.output_folder, attempt)
            if self._is_source_video(video_path):
                # страховка: выбранный исходник не удаляем
                self.log(i18n.tr("{attempt} - исходник, удаление пропущено", attempt=attempt),
                         logging.WARNING)
                continue
            thumbnail_path = os.path.join(
                self.output_folder, f"{os.path.splitext(attempt)[0]}.jpg")
            try:
                if os.path.exists(video_path):
                    os.remove(video_path)
                if os.path.exists(thumbnail_path):
                    os.remove(thumbnail_path)
            except Exception as e:
                self.log(i18n.tr("Ошибка при удалении {attempt}: {err}", attempt=attempt, err=str(e)), logging.ERROR)
                continue
            for athlete_name, attempts_list in self.athlete_mapping.items():
                if attempt in attempts_list:
                    attempts_list.remove(attempt)
            if self.attempt_assignments.pop(attempt, None) is not None:
                changed_assign = True
            self.attempt_ratings.pop(attempt, None)
            self.selected_attempts.discard(attempt)
            profile_store = self._load_profile_store()
            if attempt in profile_store:
                del profile_store[attempt]
                self._save_profile_store(profile_store)
            deleted += 1
            self.log(i18n.tr("Удален файл: {attempt}", attempt=attempt))
        if changed_assign:
            self._save_assignments()
        # точка продолжения больше не соответствует содержимому папки
        # (номера попыток удалены) - сбрасываем, иначе следующий прогон
        # продолжит нумерацию с несуществующих номеров
        self._clear_processing_state()
        return deleted

    def delete_attempt_file(self, attempt):
        """Удаление одной попытки (двухфазная кнопка в плеере) + обновление UI.
        Во время обработки не удаляет и возвращает False."""
        if self._warn_if_busy():
            return False
        self._delete_attempt_files([attempt])
        self.save_athlete_mapping()
        self.save_ratings()
        self.update_attempt_thumbnails()
        self.update_athlete_list()
        return True

    def delete_selected_attempts(self):
        """Удаляет выбранные попытки, сегменты скана и ненарезанных кандидатов."""
        if self._warn_if_busy():
            return
        seg_keys = set(getattr(self, 'selected_segments', set()) or ())
        with self._candidates_lock:
            sel_cands = [c for c in self.candidates
                         if c['status'] == 'pending' and c.get('selected')]
        if not self.selected_attempts and not seg_keys and not sel_cands:
            messagebox.showwarning(i18n.tr("Предупреждение"), i18n.tr("Не выбрано ни одной попытки для удаления"))
            return

        # Запрашиваем подтверждение: честно называем, что именно удаляется
        parts = []
        if self.selected_attempts:
            parts.append(i18n.tr("попыток: {n}", n=len(self.selected_attempts)))
        if seg_keys:
            parts.append(i18n.tr("разметок (с атлетами): {n}", n=len(seg_keys)))
        if sel_cands:
            parts.append(i18n.tr("разметок (ручной скан): {n}", n=len(sel_cands)))
        result = messagebox.askyesno(
            i18n.tr("Подтверждение"),
            i18n.tr("Удалить безвозвратно:\n{parts}?", parts='\n'.join(parts)))

        if result:
            names = list(self.selected_attempts)
            deleted = self._delete_attempt_files(names)
            self.selected_attempts.clear()

            # выбранные сегменты скана: из списка, профилей и превью
            seg_deleted = 0
            if seg_keys:
                for seg in list(self.athlete_segments):
                    if seg.get('key') not in seg_keys:
                        continue
                    seg_deleted += 1
                    jpg = self._segment_thumb_path(seg)
                    if os.path.exists(jpg):
                        try:
                            os.remove(jpg)
                        except OSError:
                            pass
                    self._segment_profiles.pop(seg.get('key'), None)
                    self.athlete_segments.remove(seg)
                self.selected_segments.clear()
                self._save_segments()
                self._save_segment_profiles()
                self.need_update_segments = True

            # выбранные ненарезанные кандидаты ручного скана
            if sel_cands:
                with self._candidates_lock:
                    thumbs = [c.get('thumbnail') for c in sel_cands]
                    keys = {id(c) for c in sel_cands}
                    self.candidates = [c for c in self.candidates if id(c) not in keys]
                    self.candidate_vars = {}
                for t in thumbs:
                    if t and os.path.exists(t):
                        try:
                            os.remove(t)
                        except OSError:
                            pass
                self.save_candidates()
                self.need_update_attempts = True
                self.update_cut_button_state()
                self.log(i18n.tr("Удалено разметок: {n}", n=len(sel_cands)))

            # Сохраняем почищенные маппинг и рейтинги
            self.save_athlete_mapping()
            self.save_ratings()

            # Обновляем счетчик
            self._update_selected_count()

            # Обновляем интерфейс
            self.update_attempt_thumbnails()
            self.update_athlete_list()

            # итог по факту: удалённые попытки (без пропущенных исходников),
            # разметки - теми же частями, что в подтверждении
            done = []
            if names:
                done.append(i18n.tr("попыток: {n}", n=deleted))
            if seg_keys:
                done.append(i18n.tr("разметок (с атлетами): {n}", n=seg_deleted))
            if sel_cands:
                done.append(i18n.tr("разметок (ручной скан): {n}", n=len(sel_cands)))
            msg = i18n.tr("Удалено:\n{parts}", parts='\n'.join(done))
            if len(names) > deleted:
                msg += '\n\n' + i18n.tr("Пропущено (исходник или ошибка, см. лог): {n}",
                                         n=len(names) - deleted)
            messagebox.showinfo(i18n.tr("Успех"), msg)

    # === Рейтинги 👍/👎 ===

    def save_ratings(self):
        """Сохраняет рейтинги попыток в файл (может зваться из фонового потока)"""
        ratings_file = os.path.join(self.output_folder, "ratings.yaml")
        with getattr(self, '_ratings_lock', threading.Lock()):
            try:
                with open(ratings_file, 'w', encoding='utf-8') as f:
                    yaml.dump(self.attempt_ratings, f, default_flow_style=False, allow_unicode=True)
            except Exception as e:
                self.log(i18n.tr("Ошибка при сохранении рейтингов: {err}", err=str(e)))

    def load_ratings(self):
        """Загружает рейтинги попыток из файла"""
        ratings_file = os.path.join(self.output_folder, "ratings.yaml")
        if os.path.exists(ratings_file):
            try:
                with open(ratings_file, 'r', encoding='utf-8') as f:
                    self.attempt_ratings = yaml.safe_load(f) or {}
            except Exception as e:
                self.log(i18n.tr("Ошибка при загрузке рейтингов: {err}", err=str(e)))
                self.attempt_ratings = {}
        else:
            self.attempt_ratings = {}

    def toggle_attempt_rating(self, attempt, rating_type):
        """Переключает рейтинг попытки (кнопки на плитке)"""
        self.rate_attempt(attempt, rating_type)

    def rate_attempt(self, attempt, rating_type):
        """Переключает рейтинг и обновляет кнопки на плитке
        (без полной перерисовки панели - плеер остаётся на месте).
        Запись на диск - в фоновом потоке: дисковый I/O в UI-потоке
        подтормаживал видео в плеере."""
        st = self.attempt_ratings.setdefault(attempt, {'up': False, 'down': False})
        st[rating_type] = not st[rating_type]
        buttons = getattr(self, '_rating_buttons', {}).get(attempt)
        if buttons:
            self.update_rating_button_style(buttons[0], buttons[1], st)
        threading.Thread(target=self.save_ratings, daemon=True).start()

    def update_rating_button_style(self, up_button, down_button, rating_state):
        """Обновляет стиль кнопок рейтинга"""
        if rating_state['up']:
            up_button.config(relief=tk.SUNKEN, bg=self.button_face_color, fg='black',
                           text='👍', font=('Arial', 9, 'normal'),
                           bd=2, highlightbackground='blue')
        else:
            up_button.config(relief=tk.RAISED, bg=self.button_face_color, fg='black',
                           text='👍', font=('Arial', 9, 'normal'),
                           bd=1, highlightbackground=self.button_face_color)

        if rating_state['down']:
            down_button.config(relief=tk.SUNKEN, bg=self.button_face_color, fg='black',
                             text='👎', font=('Arial', 9, 'normal'),
                             bd=2, highlightbackground='blue')
        else:
            down_button.config(relief=tk.RAISED, bg=self.button_face_color, fg='black',
                             text='👎', font=('Arial', 9, 'normal'),
                             bd=1, highlightbackground=self.button_face_color)

    def toggle_rating_filter(self, rating_type):
        """Переключает фильтр по рейтингу"""
        if rating_type in self.active_rating_filters:
            self.active_rating_filters.remove(rating_type)
        else:
            self.active_rating_filters.add(rating_type)
        
        # Обновляем стиль кнопок фильтров
        self.update_filter_button_styles()
        
        # Обновляем отображение попыток
        self.update_attempt_thumbnails()

    def update_filter_button_styles(self):
        """Обновляет стиль кнопок фильтров"""
        if "up" in self.active_rating_filters:
            self.filter_up_button.config(relief=tk.SUNKEN, bg=self.button_face_color, fg='black',
                                       text='👍', font=('Arial', 11, 'normal'),
                                       bd=2, highlightbackground='blue')
        else:
            self.filter_up_button.config(relief=tk.RAISED, bg=self.button_face_color, fg='black',
                                       text='👍', font=('Arial', 11, 'normal'),
                                       bd=2, highlightbackground=self.button_face_color)

        if "down" in self.active_rating_filters:
            self.filter_down_button.config(relief=tk.SUNKEN, bg=self.button_face_color, fg='black',
                                         text='👎', font=('Arial', 11, 'normal'),
                                         bd=2, highlightbackground='blue')
        else:
            self.filter_down_button.config(relief=tk.RAISED, bg=self.button_face_color, fg='black',
                                         text='👎', font=('Arial', 11, 'normal'),
                                         bd=2, highlightbackground=self.button_face_color)

    # === Фильтры ===

    def set_filter(self, filter_name):
        """Устанавливает фильтр и обновляет отображение"""
        self.filter_var.set(filter_name)

        # Обновляем визуальное состояние всех атлетов
        for widget in self.athlete_widgets:
            widget.set_selected(widget.name == filter_name)

        # Обновляем отображение попыток
        self.update_attempt_thumbnails()

        # Обновляем список атлетов
        self.update_athlete_list()

        self.log(i18n.tr("Установлен фильтр: {filter}", filter=filter_name))

    def get_filtered_attempts(self):
        """Возвращает отфильтрованный список попыток"""
        if not os.path.exists(self.output_folder):
            return []

        files = [f for f in os.listdir(self.output_folder) if f.endswith(".mp4")]
        files = [os.path.join(self.output_folder, f) for f in files]

        # Применяем фильтр по атлетам (mapping хранит базовые имена файлов,
        # сравниваем по basename; во всех ветках возвращаем полные пути)
        if self.filter_var.get() == i18n.tr("Все"):
            filtered_files = files
        elif self.filter_var.get() == i18n.tr("Неизвестно"):
            assigned = {os.path.basename(a)
                        for atts in self.athlete_mapping.values() for a in atts}
            filtered_files = [f for f in files
                              if os.path.basename(f) not in assigned]
        elif self.filter_var.get() == i18n.tr("На подтверждение"):
            # нет привязки вообще + авто-привязки (провизорные)
            assigned = {os.path.basename(a)
                        for atts in self.athlete_mapping.values() for a in atts}
            filtered_files = [f for f in files
                              if os.path.basename(f) in self.attempt_assignments
                              or os.path.basename(f) not in assigned]
        else:
            athlete = self.filter_var.get()
            # подтверждённые + неподтверждённые с предложенной авто-детекцией
            names = list(self.athlete_mapping.get(athlete, []))
            names += [n for n, a in self.attempt_assignments.items()
                      if a.get('athlete') == athlete and n not in names]
            filtered_files = [os.path.join(self.output_folder, a)
                              for a in sorted(set(names))
                              if os.path.exists(os.path.join(self.output_folder, a))]

        # 2.x: фильтр по атлетам дня (athletes.yaml)
        filtered_files = self._filter_by_athletes(filtered_files)

        # Применяем фильтры по рейтингу
        if self.active_rating_filters:
            rating_filtered_files = []
            for file_path in filtered_files:
                file_name = os.path.basename(file_path)
                if file_name in self.attempt_ratings:
                    rating = self.attempt_ratings[file_name]
                    # Показываем файл, если он соответствует хотя бы одному активному фильтру
                    if any(rating.get(filter_type, False) for filter_type in self.active_rating_filters):
                        rating_filtered_files.append(file_path)
                else:
                    # Если у файла нет рейтинга, показываем его только если нет активных фильтров
                    if not self.active_rating_filters:
                        rating_filtered_files.append(file_path)
            filtered_files = rating_filtered_files

        return sorted(filtered_files)

    # === Открытие попытки и навигация плеера по плиткам ===

    def on_attempt_double_click(self, event, attempt):
        """Обработчик двойного клика по попытке"""
        # Отменяем таймер перетаскивания
        if hasattr(self, 'drag_timer'):
            self.root.after_cancel(self.drag_timer)
            delattr(self, 'drag_timer')

        # Встроенный видеоплеер с начала попытки
        self.show_attempt_video(attempt)

    def next_attempt_after(self, key):
        """Следующая попытка (клип) по порядку плиток, или None"""
        if not key:
            return None
        names = sorted(self.attempt_checkboxes.keys())
        if key not in names:
            return None
        i = names.index(key)
        return names[i + 1] if i + 1 < len(names) else None

    def prev_attempt_before(self, key):
        """Предыдущая попытка (клип) по порядку плиток, или None"""
        if not key:
            return None
        names = sorted(self.attempt_checkboxes.keys())
        if key not in names:
            return None
        i = names.index(key)
        return names[i - 1] if i > 0 else None

    def show_attempt_video(self, attempt):
        """Двойной клик по попытке: нарезанный клип (строка-имя) или оригинал
        с начала попытки (AttemptInfo) - встроенный плеер."""
        if isinstance(attempt, str):
            src = self.get_absolute_path(attempt)
            if not os.path.exists(src):
                messagebox.showinfo(i18n.tr("Превью"), i18n.tr("Клип не найден: {attempt}", attempt=attempt))
                return
            # нарезанные клипы хранятся в обычной скорости
            VideoPreviewPopup(self, src, 0.0, i18n.tr("Попытка {attempt}", attempt=attempt), factor=1,
                              attempt=attempt)
            return
        src = self.get_absolute_path(attempt.source_video)
        if not os.path.exists(src):
            messagebox.showinfo(i18n.tr("Превью"), i18n.tr("Исходный файл не найден"))
            return
        factor = self._preview_slowmo_factor()
        start_real = max(0.0, float(attempt.start) - 1.0)
        dur_real = max(0.0, float(attempt.end) - start_real)
        end_pad = float(self.processing_params.get('attempt_end_padding', 0.5))
        VideoPreviewPopup(self, src,
                          start_real * factor if factor > 1 else start_real,
                          i18n.tr("Попытка {attempt:04d}", attempt=attempt.number), factor=factor,
                          attempt=attempt,
                          interval=(start_real, float(attempt.end) + end_pad),
                          clip_bytes=self._estimate_output_bytes(src, dur_real),
                          from_original=True)
