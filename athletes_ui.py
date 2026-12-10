"""Атлеты: привязка попыток к атлетам (маппинг, авто-привязка по банкам,
подтверждение), панель «Атлеты / Скан» (вкладки, список атлетов, фильтры,
сегменты скана), чип/выбор атлета на плитке попытки, контекстное меню и
перетаскивание плитки на атлета, детекция по банкам. Вынесено из app.py
без изменения поведения.

Функция временно скрыта (стабилизация основного функционала): панель
создаётся, но не добавляется в окно (см. _build_athletes_panel), поэтому
большая часть кода не используется. Код сохранён для возврата функции
(issue #4) - не удалять как мёртвый. Логика атрибуции -
athlete_attribution.AthleteAttribution, здесь делегирующие свойства,
обёртки и UI.

Методы приложения - в AthletesMixin (FreestyleParserApp наследует его).
"""

import logging
import os
import tkinter as tk
import traceback
from tkinter import messagebox, ttk

import cv2
import numpy as np

import i18n
from Components import AthleteWidget
from utils import extract_athlete_difference, get_dominant_colors


class AthletesMixin:
    """Атлеты: привязка попыток и панель «Атлеты / Скан» (см. docstring
    модуля)."""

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

    def _build_athletes_panel(self):
        """Панель «Атлеты / Скан» (сейчас скрыта: создаётся, но не
        добавляется в окно - см. комментарий ниже)."""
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

    def _tile_sims(self, attempt, store, banks):
        """Кандидаты атрибуции плитки [(атлет, похожесть)] по убыванию."""
        if attempt not in store or not banks:
            return []
        try:
            return sorted(((ath, self._attempt_athlete_sim(store[attempt], b)[0])
                           for ath, b in banks.items()), key=lambda kv: -kv[1])
        except Exception:
            return []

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
