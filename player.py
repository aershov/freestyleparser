"""Встроенный видеоплеер-попап (VideoPreviewPopup), вынесен из app.py."""

import logging
import os
import time
import tkinter as tk
from tkinter import messagebox
import tkinter.font as tkfont

import cv2
from PIL import Image, ImageTk

import i18n
from utils import open_capture_seekable


def _live_num_str(num):
    """Номер live-попытки в формате файла (0005)."""
    return f"{num:04d}"


class VideoPreviewPopup:
    """Встроенный видеоплеер-попап (cv2 + ImageTk, без внешних зависимостей).
    Space/клик - пауза, стрелки - перемотка, Esc - закрыть. Времена в статусе
    и для внешнего плеера - в реальных секундах (factor - замедление записи)."""

    MAX_WIDTH = 960
    MAX_HEIGHT = 720  # вертикальное видео: вписываем и по высоте

    @staticmethod
    def _freeze_label_width(lbl, samples):
        """Фиксирует ширину Label по самому длинному из вариантов текста:
        динамический текст иначе меняет ширину виджета и дёргает окно плеера."""
        longest = max(samples, key=len)
        fnt = tkfont.Font(font=lbl.cget('font'))
        avg = max(1.0, fnt.measure(longest) / max(1, len(longest)))
        lbl.configure(width=max(1, round(fnt.measure(longest) / avg)))

    def _measure_stream_fps(self, fps_meta):
        """Фактическая частота кадров потока (кадров на секунду файлового
        времени, по POS_MSEC). Метаданные контейнера могут врать: mp4-клип
        из 50i-источника декларирует 50 к/с, а декодер выдаёт 25 - по ним
        плеер играл вдвое быстрее реального времени."""
        cap = self.cap
        ms_first = None
        ms_last = None
        n = 0
        while n < 60:
            if not cap.grab():
                break
            ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if ms_first is None:
                ms_first = ms
            ms_last = ms
            n += 1
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, 0.0)
        except Exception:
            pass
        if n < 5 or ms_first is None or ms_last is None or ms_last <= ms_first:
            return fps_meta
        return (n - 1) / ((ms_last - ms_first) / 1000.0)

    def __init__(self, app, video_path, start_file_sec, title, factor=1,
                 attempt=None, live=False, live_index=0, interval=None,
                 clip_bytes=None, cand=None, from_original=False):
        self.app = app
        self._path = video_path
        self.attempt = attempt
        # оценка размера нарезки при просмотре из исходника (None = сам файл)
        self._clip_bytes = clip_bytes or 0
        # Режим live (просмотр без сохранения): навигация по self.app.live_attempts,
        # кнопки сохранения (или клавиши A/S), границы попытки = интервал просмотра.
        # interval=(t0,t1) реальных секунд - для одиночного просмотра (кандидат)
        self._live = live
        self._live_idx = live_index
        # кандидат (просмотр из исходника): переход «Продолжать»/Shift+стрелки
        # по списку ожидающих кандидатов
        self._cand = cand
        self._cand_key = self.app._candidate_key(cand) if cand is not None else None
        # просмотр из оригинала: кнопка удаления плеера недоступна
        self.from_original = from_original
        self._interval = interval   # (t0, t1) реальных секунд границы просмотра
        self._inside = True     # находимся ли внутри интервала (для границы)
        # ключ атрибуции: клип-строка или номер AttemptInfo (NNNN.mp4)
        self.athlete_key = attempt if isinstance(attempt, str) \
            else (f"{attempt.number:04d}.mp4" if attempt is not None else None)
        self._next_key = None
        self.factor = max(1, factor)
        self.playing = True
        # скорость относительно РЕАЛЬНОГО времени: x1 = как в жизни.
        # В _tick она умножается на factor (замедление записи файла)
        self.speed = 1.0
        self._carry = 0.0  # дробный остаток продвигаемых кадров
        self._after_id = None  # id отложенного тика (для отмены)
        self.cap = open_capture_seekable(video_path)
        if not self.cap.isOpened():
            messagebox.showinfo(i18n.tr("Превью"), i18n.tr("Не удалось открыть видео"))
            return
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        # фактическая частота потока: метаданные mp4-клипов из 50i-источников
        # заявляют 50 к/с, а декодер выдаёт 25 - иначе плеер играет x2
        fps = self._measure_stream_fps(fps)
        # реальная скорость контента = fps * factor кадров/с; показываем
        # максимум 25 к/с, остальные кадры проматываем grab() - та же
        # скорость движения при меньшей нагрузке на декод
        self.base_rate = fps * self.factor          # кадров/с при x1 (реал)
        self.disp_fps = min(self.base_rate, 25.0)
        self.frame_delay = 1000.0 / max(1.0, self.disp_fps)
        # длительность клипа в реальных секундах (для статуса)
        n_frames = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        self.total_real = n_frames / fps / self.factor if fps else 0.0
        # размер файла для статуса
        try:
            size = os.path.getsize(video_path)
            self._size_str = (i18n.tr("{n:.1f} ГБ", n=size / 1024 ** 3) if size >= 1024 ** 3
                              else i18n.tr("{n:.0f} МБ", n=size / 1024 ** 2))
        except OSError:
            self._size_str = ""
        self.top = tk.Toplevel(app.root)
        self.top.title(title)
        self.top.protocol("WM_DELETE_WINDOW", self.close)
        self.label = tk.Label(self.top, bg='black', cursor="hand2")
        self.label.pack()
        bar = tk.Frame(self.top)
        bar.pack(fill=tk.X)
        self.status_var = tk.StringVar()
        self._status_lbl = tk.Label(bar, textvariable=self.status_var, anchor='w')
        self._status_lbl.pack(side=tk.LEFT, padx=6)
        # фиксированная ширина: секунды/скорость меняются каждый кадр,
        # иначе окно плеера дёргается
        self._freeze_label_width(self._status_lbl, [
            i18n.tr("{state} x{speed:g} реал "
                    "{time:.1f}{total}{size}",
                    state="⏸", speed=0.0625, time=9999.9,
                    total="/9999.9с", size=" · 9.9 ГБ · попытка ≈99.9 МБ"),
        ])
        ext_btn = tk.Button(bar, text="⧉", width=2,
                            command=self.open_external)
        ext_btn.pack(side=tk.RIGHT, padx=6, pady=3)
        app._attach_tooltip(ext_btn, i18n.tr("Открыть во внешнем плеере\n"
                                             "(macOS - QuickTime, Windows/Linux - VLC)"))

        # Подсказки хоткеев - отдельной строкой: иначе длинная подсказка
        # в одной панели со статусом делает окно шире видео
        hint_bar = tk.Frame(self.top)
        hint_bar.pack(fill=tk.X)
        tk.Label(hint_bar, text=i18n.tr("Space/клик - пауза   ← → ±2с   ↑ ↓ ±10с   "
                                        "⇧↑ x2 (до x16)   ⇧↓ x0.5   "
                                        "⇧→ след. попытка   ⇧← пред.   Esc - закрыть"),
                 fg='#666666').pack(side=tk.LEFT, padx=6)

        # Панель управления: повтор, автопереход, выбор атлета
        ctrl = tk.Frame(self.top)
        ctrl.pack(fill=tk.X)
        self.loop_var = tk.BooleanVar(value=False)
        # «Продолжать просмотр» запоминается глобально (settings.yaml, ui.*)
        ui = app.settings.setdefault('ui', {})
        self.auto_next_var = tk.BooleanVar(value=bool(ui.get('player_auto_next', False)))

        def _save_auto_next(*_):
            ui['player_auto_next'] = bool(self.auto_next_var.get())
            app._save_settings()
        self.auto_next_var.trace_add('write', _save_auto_next)
        tk.Checkbutton(ctrl, text=i18n.tr("Повтор"), variable=self.loop_var).pack(side=tk.LEFT, padx=4)
        self._next_key = app.next_attempt_after(self.athlete_key) \
            if self.athlete_key else None
        cb = tk.Checkbutton(ctrl, text=i18n.tr("Продолжать просмотр"),
                            variable=self.auto_next_var)
        if self._live:
            # в live-режиме переход - по списку найденных попыток, всегда доступен
            cb.pack(side=tk.LEFT, padx=4)
            # --- кнопки сохранения + индикация текущей/предыдущей ---
            self._save_busy = False
            # варианты текста кнопок сохранения - для фиксации ширины
            self._save_btn_samples = [
                i18n.tr("💾 {word} —", word=w)
                for w in (i18n.tr("Пред."), i18n.tr("Текущая"))
            ] + [
                i18n.tr("✓ {num} сохранена", num="0000"),
                i18n.tr("⏳ {num} запланирована", num="0000"),
                i18n.tr("💾 {word} {num}", word=i18n.tr("Текущая"), num="0000"),
            ]
            self.save_prev_btn = tk.Label(ctrl, text=i18n.tr('💾 Пред. —'), font=('Arial', 9),
                                          cursor='hand2', padx=6, pady=2,
                                          bg='#c8e6c9')
            self.save_prev_btn.bind('<Button-1>', lambda e: self._save_live('prev'))
            self.save_prev_btn.pack(side=tk.LEFT, padx=(14, 4))
            self.save_cur_btn = tk.Label(ctrl, text=i18n.tr('💾 Текущая —'), font=('Arial', 9),
                                         cursor='hand2', padx=6, pady=2,
                                         bg='#c8e6c9')
            self.save_cur_btn.bind('<Button-1>', lambda e: self._save_live('cur'))
            self.save_cur_btn.pack(side=tk.LEFT, padx=4)
            self._freeze_label_width(self.save_prev_btn, self._save_btn_samples)
            self._freeze_label_width(self.save_cur_btn, self._save_btn_samples)
            self._live_status_var = tk.StringVar()
            self._live_status_lbl = tk.Label(ctrl, textvariable=self._live_status_var,
                                             fg='#1565c0', font=('Arial', 9, 'bold'))
            self._live_status_lbl.pack(side=tk.LEFT, padx=8)
            self._freeze_label_width(self._live_status_lbl, [
                i18n.tr("Текущая: {cur} · Пред.: {prev}",
                        cur="0000", prev="0000"),
            ])
        elif self._next_key or self._cand_key is not None:
            cb.pack(side=tk.LEFT, padx=4)
        else:
            cb.pack(side=tk.LEFT, padx=4)
            cb.config(state=tk.DISABLED)
        if self._cand is not None:
            self._build_keep_btns(ctrl)
        self._ctrl = ctrl
        if self.attempt is not None and not self.from_original:
            # рейтинг попытки прямо из плеера (как 👍/👎 на плитке)
            self.rate_up_btn = tk.Button(ctrl, text='👍', width=3, bd=1,
                                         command=lambda: self._rate('up'))
            self.rate_up_btn.pack(side=tk.LEFT, padx=(10, 1))
            self.rate_down_btn = tk.Button(ctrl, text='👎', width=3, bd=1,
                                           command=lambda: self._rate('down'))
            self.rate_down_btn.pack(side=tk.LEFT, padx=1)
            self._refresh_rating_btns()
        if self.attempt is not None and not self.from_original:
            self._rebuild_selector()
            # двухфазное удаление: 1-й клик - краснеет, 2-й - удаляет и закрывает
            self._del_armed = False
            # tk.Label, а не tk.Button: на macOS aqua Button игнорирует bg -
            # красная фаза не была бы видна
            self.del_btn = tk.Label(ctrl, text=i18n.tr('🗑 Удалить'), font=('Arial', 9),
                                    cursor='hand2', padx=6, pady=2,
                                    bg='#dddddd')
            self._del_default_bg = self.del_btn.cget('bg')
            self.del_btn.bind('<Button-1>', lambda e: self._delete_two_phase())
            self.del_btn.pack(side=tk.RIGHT, padx=6)

        self._seek_readable(max(0.0, start_file_sec) * 1000)
        self.top.bind('<space>', lambda e: self.toggle_play())
        self.top.bind('<Escape>', lambda e: self.close())
        self.top.bind('<Left>', lambda e: self.seek(-2))
        self.top.bind('<Right>', lambda e: self.seek(2))
        self.top.bind('<Up>', lambda e: self.seek(-10))
        self.top.bind('<Down>', lambda e: self.seek(10))
        self.top.bind('<Shift-Up>', lambda e: self.change_speed(2.0))
        self.top.bind('<Shift-Down>', lambda e: self.change_speed(0.5))
        self.top.bind('<Shift-Right>', lambda e: self._goto(1))
        self.top.bind('<Shift-Left>', lambda e: self._goto(-1))
        if self._live:
            # сохранение с клавиатуры: S (ы) - текущая, A (ф) - предыдущая
            self.top.bind('<Key>', self._hotkey_save)
        self.label.bind('<ButtonPress-1>', self._on_video_press)
        self.label.bind('<B1-Motion>', self._on_video_motion)
        self.label.bind('<ButtonRelease-1>', self._on_video_release)
        # плеер поверх основного окна, не теряется под ним
        self.top.attributes('-topmost', True)
        self.top.lift()
        self.top.focus_force()
        # один экземпляр плеера: новый показ закрывает предыдущий
        # (два grab_set на macOS конфликтуют и окно может пропадать);
        # close() сохраняет геометрию - поэтому старый закрываем ДО
        # позиционирования нового
        old = getattr(app, '_preview_popup', None)
        if old is not None and old is not self and old.top.winfo_exists():
            old.close()
        app._preview_popup = self
        if self._live:
            # live-режим: позиционируемся на выбранную попытку (интервал,
            # заголовок, кнопки) вместо клиппового seek от start_file_sec
            self._load_live_entry(self._live_idx)
        # позиция: по центру горизонтали у верхнего края; между попытками
        # сохраняем геометрию окна (для 'Продолжать' и Shift+стрелок)
        self.top.update_idletasks()
        prev_geom = getattr(app, '_popup_geometry', None)
        if prev_geom:
            self.top.geometry(prev_geom)
        else:
            w = self.top.winfo_reqwidth()
            x = max(0, (self.top.winfo_screenwidth() - w) // 2)
            self.top.geometry(f"+{x}+80")
        self.top.grab_set()
        self._tick()

    def _tick(self):
        # идемпотентность: гасим зависший after предыдущей цепочки.
        # Иначе быстрое пауза/плей (двойной Space, assign из селектора)
        # запускает вторую цепочку - и скорость удваивается
        if getattr(self, '_after_id', None):
            try:
                self.top.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        if not self.playing or not self.top.winfo_exists():
            return
        # сколько кадров файла пройти за тик показа: базовая скорость x speed
        v = self.base_rate * self.speed / self.disp_fps
        self._carry += v
        n = int(self._carry)
        self._carry -= n
        if n == 0:
            # замедление (x0.5 и ниже): в этот тик кадр не продвигаем, иначе
            # read() ниже всё равно берёт кадр и скорость остаётся x1
            self._after_id = self.top.after(max(1, int(self.frame_delay)), self._tick)
            return
        for _ in range(n - 1):
            if not self.cap.grab():
                self._on_end()
                return
        ok, frame = self.cap.read()
        if not ok:
            self._on_end()
            return
        self._show(frame)
        # live-режим: граница попытки - пауза или переход к следующей.
        # За пределами интервала (перематывали стрелками) играем свободно,
        # повторный вход не ловим, чтобы не зациклиться на границе
        if self._interval is not None and self._inside \
                and self._real_time() >= self._interval[1]:
            self._inside = False
            self._on_boundary()
            return
        self._after_id = self.top.after(max(1, int(self.frame_delay)), self._tick)

    def _on_boundary(self):
        """Достигли конца интервала просмотра (если интервал задан):
        Повтор - с начала интервала; 'Продолжать' - следующая попытка
        (в live-режиме по списку найденных, у кандидатов - по списку
        ожидающих кандидатов, у клипов - по нарезанным клипам); иначе пауза."""
        if self.loop_var.get():
            self.cap.set(cv2.CAP_PROP_POS_MSEC, self._interval[0] * self.factor * 1000)
            self._inside = True
            self._tick()
            return
        if self._live and self.auto_next_var.get() \
                and self._live_idx + 1 < len(self.app.live_attempts):
            self._goto(1)
            return
        if not self._live and self.auto_next_var.get() and self._goto(1):
            return
        self.playing = False
        self._update_status()

    def _goto(self, delta):
        """Shift+стрелки: следующая/предыдущая попытка в том же окне.
        live-режим - по списку найденных попыток, у кандидатов - по ожидающим
        кандидатам, иначе по сохранённым клипам. True - переход состоялся."""
        if self._live:
            idx = self._live_idx + delta
            if not (0 <= idx < len(self.app.live_attempts)):
                return False
            self._load_live_entry(idx)
            self._show_after_load()
            return True
        if self._cand_key is not None:
            cands = [c for c in self.app.candidates if c['status'] == 'pending']
            keys = [self.app._candidate_key(c) for c in cands]
            if self._cand_key not in keys:
                return False
            i = keys.index(self._cand_key) + delta
            if not (0 <= i < len(keys)):
                return False
            self._load_candidate(cands[i])
            self._show_after_load()
            return True
        keys = sorted(self.app.attempt_checkboxes.keys())
        if self.athlete_key not in keys:
            return False
        i = keys.index(self.athlete_key) + delta
        if not (0 <= i < len(keys)):
            return False
        nxt = keys[i]
        src = self.app.get_absolute_path(nxt)
        if not os.path.exists(src):
            return False
        self.attempt = self.athlete_key = nxt
        self._load_video(src, 0.0, i18n.tr("Попытка {attempt}", attempt=nxt))
        self._rebuild_selector()
        self._refresh_rating_btns()
        self._show_after_load()
        return True

    def _show_after_load(self):
        """Кадр после перехода к другой попытке в том же окне"""
        if self.top.winfo_exists():
            if self.playing:
                self._tick()
            else:
                ok, frame = self.cap.read()
                if ok:
                    self._show(frame)

    def _load_candidate(self, cand):
        """Загрузка кандидата в то же окно: интервал границы попытки,
        seek на начало, заголовок, оценка размера нарезки."""
        src = self.app.get_absolute_path(cand.get('file', ''))
        start_real = max(0.0, float(cand.get('start', 0)) - 1.0)
        # пауза в конце попытки (+запас на выбег), как при первом открытии
        interval = (start_real,
                    float(cand.get('end', 0))
                    + float(self.app.processing_params.get('attempt_end_padding', 0.5)))
        self._interval = interval
        self._inside = True
        self._cand = cand
        self._cand_key = self.app._candidate_key(cand)
        self._load_video(src,
                         start_real * self.factor if self.factor > 1 else start_real,
                         self.app._candidate_title(cand),
                         clip_bytes=self.app._estimate_output_bytes(src, interval[1] - interval[0]))
        self._refresh_keep_btns()

    def _build_keep_btns(self, ctrl):
        """[💾 Сохранять][✕ Не сохранять] в плеере из оригинала: дублируют
        галку разметки, чтобы отмечать сохраняемое прямо при просмотре."""
        self.keep_btn = tk.Label(ctrl, text=i18n.tr('💾 Сохранять'),
                                 font=('Arial', 9), cursor='hand2',
                                 padx=6, pady=2)
        self.keep_btn.bind('<Button-1>', lambda e: self._set_cand_keep(True))
        self.keep_btn.pack(side=tk.LEFT, padx=(14, 2))
        self.skip_btn = tk.Label(ctrl, text=i18n.tr('✕ Не сохранять'),
                                 font=('Arial', 9), cursor='hand2',
                                 padx=6, pady=2)
        self.skip_btn.bind('<Button-1>', lambda e: self._set_cand_keep(False))
        self.skip_btn.pack(side=tk.LEFT, padx=2)
        self._refresh_keep_btns()

    def _set_cand_keep(self, flag):
        if self._cand is None:
            return
        self._cand['selected'] = bool(flag)
        self.app.save_candidates()
        self.app.need_update_attempts = True
        self.app.update_cut_button_state()
        self._refresh_keep_btns()

    def _refresh_keep_btns(self):
        if getattr(self, 'keep_btn', None) is None or \
                not self.keep_btn.winfo_exists():
            return
        sel = bool(self._cand.get('selected'))
        self.keep_btn.config(bg='#4caf50' if sel else '#dddddd',
                             fg='white' if sel else 'black')
        self.skip_btn.config(bg='#e57373' if not sel else '#dddddd',
                             fg='white' if not sel else 'black')

    def _on_video_press(self, e):
        """Начало клика/перетаскивания за видео"""
        self._drag_start = (e.x_root, e.y_root)
        self._win_pos = (self.top.winfo_x(), self.top.winfo_y())
        self._dragged = False

    def _on_video_motion(self, e):
        """Перетаскивание окна за видео (порог 4px отличает от клика)"""
        if not getattr(self, '_drag_start', None):
            return
        dx = e.x_root - self._drag_start[0]
        dy = e.y_root - self._drag_start[1]
        if abs(dx) + abs(dy) > 4:
            self._dragged = True
        if self._dragged:
            self.top.geometry(f"+{self._win_pos[0] + dx}+{self._win_pos[1] + dy}")

    def _on_video_release(self, e):
        """Без перетаскивания это клик - пауза/плей"""
        start = getattr(self, '_drag_start', None)
        self._drag_start = None
        if start and not self._dragged:
            self.toggle_play()

    def _on_end(self):
        """Конец клипа/файла: Повтор - с начала; Продолжать - следующая попытка
        в том же окне (без пересоздания плеера). В live-режиме - по списку
        найденных попыток."""
        if self.loop_var.get():
            start = self._interval[0] if self._interval is not None else 0.0
            self.cap.set(cv2.CAP_PROP_POS_MSEC, start * self.factor * 1000)
            self._inside = True
            self._tick()
            return
        if self._live:
            if self.auto_next_var.get() \
                    and self._live_idx + 1 < len(self.app.live_attempts):
                self._goto(1)
                return
            self.playing = False
            self._update_status()
            return
        if self._cand_key is not None:
            if self.auto_next_var.get() and self._goto(1):
                return
            self.playing = False
            self._update_status()
            return
        if self.auto_next_var.get() and self._next_key:
            nxt = self._next_key
            src = self.app.get_absolute_path(nxt)
            if not os.path.exists(src):
                self.playing = False
                self._update_status()
                return
            self.attempt = nxt
            self.athlete_key = nxt
            self._load_video(src, 0.0, i18n.tr("Попытка {attempt}", attempt=nxt))
            self._rebuild_selector()
            self._refresh_rating_btns()
            if self.top.winfo_exists():
                self._tick()
            return
        self.playing = False
        self._update_status()

    def _rebuild_selector(self):
        """Пересборка общего селектора атлета при смене попытки"""
        if self.attempt is None:
            return
        if getattr(self, '_sel_frame', None) and self._sel_frame.winfo_exists():
            self._sel_frame.destroy()
        self._sel_frame, self._sel_refresh = self.app._athlete_selector(
            self._ctrl, self.athlete_key, self._assign,
            on_open=self._pause,
            on_confirm=self._confirm_and_refresh)
        self._sel_frame.pack(side=tk.LEFT, padx=(8, 4))

    def _confirm_and_refresh(self, key, athlete):
        """Подтверждение авто-привязки из плеера + обновление селектора"""
        self.app.confirm_assignment(key, athlete)
        self._sel_refresh()

    def _rate(self, kind):
        """Рейтинг 👍/👎 из плеера + синхронизация кнопок плеера"""
        if not self.athlete_key:
            return
        self.app.rate_attempt(self.athlete_key, kind)
        self._refresh_rating_btns()

    def _refresh_rating_btns(self):
        """Стиль кнопок рейтинга плеера по текущему состоянию попытки"""
        if getattr(self, 'rate_up_btn', None) is None or not self.top.winfo_exists():
            return
        st = self.app.attempt_ratings.get(self.athlete_key) \
            or {'up': False, 'down': False}
        self.app.update_rating_button_style(
            self.rate_up_btn, self.rate_down_btn, st)

    def _pause(self):
        """Пауза при открытии селектора атлета"""
        if self.playing:
            self.playing = False
            self._update_status()

    def _delete_two_phase(self):
        """Удаление клипа попытки: 1-й клик - армирование (красная),
        2-й (не раньше чем через 0.6с, от случайного даблклика) - удалить."""
        if not self._del_armed:
            self._del_armed = True
            self._del_armed_t = time.monotonic()
            self.del_btn.config(text=i18n.tr('🗑 Точно удалить?'), bg='#d32f2f',
                                fg='white')
            return
        if time.monotonic() - self._del_armed_t < 0.6:
            return
        if self.app.delete_attempt_file(self.athlete_key) is False:
            self._disarm_delete()  # идёт обработка - клип не удалён
            return
        self.close()

    def _disarm_delete(self):
        """Сброс армированной кнопки удаления при других действиях"""
        if getattr(self, '_del_armed', False) and self.top.winfo_exists():
            self._del_armed = False
            self.del_btn.config(text=i18n.tr('🗑 Удалить'), bg=self._del_default_bg,
                                fg='black')
    def _assign(self, choice):
        """Привязка из плеера (общий селектор) + продолжение просмотра"""
        self.app._on_selector_assign(self.athlete_key, choice)
        self._sel_refresh()
        self.app.update_attempt_thumbnails()
        self.playing = True
        self._tick()

    def _seek_readable(self, start_ms):
        """Seek + проверка, что первый кадр реально декодируется. У конца
        AVCHD (длинные GOP) позиция по timestamp может не декодироваться -
        тогда отступаем назад по 0.5с (до 6с). True - кадр прочитан."""
        step = 500
        for i in range(13):
            ms = max(0.0, start_ms - i * step)
            self.cap.set(cv2.CAP_PROP_POS_MSEC, ms)
            ok, _frame = self.cap.read()
            if ok:
                self.cap.set(cv2.CAP_PROP_POS_MSEC, ms)
                return True
        return False

    def _load_video(self, video_path, start_file_sec=0.0, title=None,
                    clip_bytes=None):
        """Загрузка нового клипа в то же окно плеера: чекбоксы, скорость,
        геометрия и позиция окна сохраняются."""
        self._path = video_path
        self._clip_bytes = clip_bytes or 0
        self._disarm_delete()
        if getattr(self, '_after_id', None):
            try:
                self.top.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        try:
            self.cap.release()
        except Exception:
            pass
        self.cap = open_capture_seekable(video_path)
        if not self.cap.isOpened():
            self.close()
            return
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        fps = self._measure_stream_fps(fps)
        self.base_rate = fps * self.factor
        self.disp_fps = min(self.base_rate, 25.0)
        self.frame_delay = 1000.0 / max(1.0, self.disp_fps)
        n_frames = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        self.total_real = n_frames / fps / self.factor if fps else 0.0
        try:
            size = os.path.getsize(video_path)
            self._size_str = (i18n.tr("{n:.1f} ГБ", n=size / 1024 ** 3) if size >= 1024 ** 3
                              else i18n.tr("{n:.0f} МБ", n=size / 1024 ** 2))
        except OSError:
            self._size_str = ""
        start_ms = max(0.0, start_file_sec) * 1000
        if fps and n_frames:
            # seek за концом файла даёт пустой экран - клэмпим в границы
            start_ms = min(start_ms, max(0.0, n_frames / fps * 1000 - 500))
        if not self._seek_readable(start_ms):
            # даже с отступом кадр не декодируется - останавливаем, чтобы
            # тик не ушёл в _on_end с пустым экраном
            self.playing = False
        self._carry = 0.0
        if title:
            self.top.title(title)
        self._next_key = self.app.next_attempt_after(self.athlete_key)
        self.top.lift()

    def _show(self, frame):
        h, w = frame.shape[:2]
        k = min(self.MAX_WIDTH / w, self.MAX_HEIGHT / h)
        if k < 1:
            frame = cv2.resize(frame, (max(1, int(w * k)), max(1, int(h * k))),
                               interpolation=cv2.INTER_AREA)
        photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        self.label.configure(image=photo)
        self.label.image = photo
        self._update_status()

    def _real_time(self):
        """Текущая позиция в реальных секундах"""
        return self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 / self.factor

    def _update_status(self):
        state = "▶" if self.playing else "⏸"
        total = i18n.tr("/{t:.1f}с", t=self.total_real) if self.total_real > 0 else ""
        size = f" · {self._size_str}" if getattr(self, '_size_str', '') else ""
        if getattr(self, '_clip_bytes', 0) > 0:
            # просмотр из исходника: показываем и размер самой попытки
            size += i18n.tr(" · попытка ≈{size}", size=self.app._fmt_size(self._clip_bytes))
        self.status_var.set(i18n.tr("{state} x{speed:g} реал "
                                    "{time:.1f}{total}{size}",
                                    state=state, speed=self.speed,
                                    time=self._real_time(), total=total, size=size))

    def change_speed(self, mult):
        """Shift+стрелки: скорость в реальном времени, 4 нажатия в каждую
        сторону (x2..x16 и x0.5..x0.0625)"""
        self.speed = min(16.0, max(0.0625, self.speed * mult))
        self._update_status()

    def toggle_play(self):
        self.playing = not self.playing
        self._disarm_delete()
        if self.playing:
            self._tick()
        else:
            self._update_status()

    def seek(self, delta_real_sec):
        """Перемотка в РЕАЛЬНЫХ секундах (стрелки), с показом кадра"""
        self._disarm_delete()
        cur = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        self.cap.set(cv2.CAP_PROP_POS_MSEC,
                     max(0.0, cur + delta_real_sec * self.factor * 1000))
        # если перемотали внутрь интервала попытки - снова ловим её границу
        if self._interval is not None:
            self._inside = self._real_time() < self._interval[1]
        ok, frame = self.cap.read()
        if ok:
            self._show(frame)

    # --- live-режим: загрузка попытки, сохранение, индикация ---

    def _load_live_entry(self, idx):
        """Загрузка live-попытки: интервал просмотра (с запасами),
        seek на его начало, заголовок, кнопки сохранения."""
        if not (0 <= idx < len(self.app.live_attempts)):
            return
        la = self.app.live_attempts[idx]
        self._live_idx = idx
        sp = float(self.app.processing_params.get('attempt_start_padding', 2))
        ep = float(self.app.processing_params.get('attempt_end_padding', 0.5))
        t0 = max(0.0, la['start'] - sp)
        t1 = la['end'] + ep
        self._interval = (t0, t1)
        src = la['file']
        if not os.path.exists(src):
            self.app.log(i18n.tr("Исходник не найден: {file}", file=src), logging.ERROR)
            self.playing = False
            self._update_status()
            return
        self._load_video(src, t0 * self.factor,
                         i18n.tr("Попытка {attempt} · клип "
                                 "{start:.0f}–{end:.0f}с — просмотр без сохранения",
                                 attempt=_live_num_str(la['num']),
                                 start=la['start'], end=la['end']),
                         clip_bytes=self.app._estimate_output_bytes(src, t1 - t0))
        self._inside = True
        self._refresh_live_ui()

    def _refresh_live_ui(self):
        """Кнопки сохранения + метка 'Текущая: NNNN · Пред.: NNNN'"""
        if not getattr(self, 'save_cur_btn', None) or not self.top.winfo_exists():
            return
        live = self.app.live_attempts
        idx = self._live_idx
        cur = live[idx] if 0 <= idx < len(live) else None
        prev = live[idx - 1] if 1 <= idx <= len(live) else None

        def _set(btn, la, word):
            if la is None:
                btn.config(text=i18n.tr("💾 {word} —", word=word), bg='#eeeeee', fg='#999999')
            elif la.get('saved'):
                btn.config(text=i18n.tr("✓ {num} сохранена", num=_live_num_str(la['num'])),
                           bg='#eeeeee', fg='#2e7d32')
            elif la.get('queued'):
                btn.config(text=i18n.tr("⏳ {num} запланирована", num=_live_num_str(la['num'])),
                           bg='#ffe082', fg='black')
            else:
                btn.config(text=i18n.tr("💾 {word} {num}", word=word, num=_live_num_str(la['num'])),
                           bg='#c8e6c9', fg='black')
        _set(self.save_prev_btn, prev, i18n.tr("Пред."))
        _set(self.save_cur_btn, cur, i18n.tr("Текущая"))
        cur_s = _live_num_str(cur['num']) if cur else '—'
        prev_s = _live_num_str(prev['num']) if prev else '—'
        self._live_status_var.set(i18n.tr("Текущая: {cur} · Пред.: {prev}", cur=cur_s, prev=prev_s))

    def _save_live(self, which):
        """Клик/хоткей сохранения: 'cur' - текущая попытка, 'prev' - предыдущая.
        Remux из UI-потока зависал плеер, поэтому здесь только помечаем попытку
        (чекбокс в панели включается); запись на диск - пакетом после закрытия
        плеера (_flush_live_saves_if_needed) или кнопкой «Сохранить выбранные»."""
        live = self.app.live_attempts
        idx = self._live_idx if which == 'cur' else self._live_idx - 1
        if not (0 <= idx < len(live)):
            return
        la = live[idx]
        if la.get('saved'):
            return
        la['queued'] = True
        lv = self.app.live_vars
        if la['num'] in lv:
            lv[la['num']].set(True)
        else:
            lv[la['num']] = tk.BooleanVar(value=True)
        self.app.need_update_attempts = True
        self._refresh_live_ui()
        self.app.log(i18n.tr("Попытка {attempt} отмечена к сохранению - "
                             "запишется на диск после закрытия плеера",
                             attempt=_live_num_str(la['num'])))

    def _hotkey_save(self, event):
        """S/Ы - сохранить текущую, A/Ф - предыдущую (учёт RU-раскладки)"""
        ch = (event.char or '').lower()
        if ch in ('s', 'ы'):
            self._save_live('cur')
        elif ch in ('a', 'ф'):
            self._save_live('prev')

    def open_external(self):
        t_real = self._real_time()
        self.close()
        # open_video сам пересчитает реальное время в файловое
        self.app.open_video(self._path, at_real_seconds=t_real)

    def close(self):
        self.playing = False
        # запоминаем геометрию окна для следующего показа
        try:
            if self.top.winfo_exists():
                self.app._popup_geometry = self.top.geometry()
        except Exception:
            pass
        try:
            if getattr(self.app, '_preview_popup', None) is self:
                self.app._preview_popup = None
        except Exception:
            pass
        try:
            self.cap.release()
        except Exception:
            pass
        if self.top.winfo_exists():
            self.top.destroy()
        # live-режим: сохраняем пакетом всё отмеченное в плеере (S/A ставят
        # только чекбокс - remux в UI-потоке зависал)
        if getattr(self, '_live', False):
            try:
                self.app.root.after(0, self.app._flush_live_saves_if_needed)
            except RuntimeError:
                pass
