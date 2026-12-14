"""Разметки под сеткой попыток: кандидаты ручного скана (состояние,
candidates.yaml, плитки, нарезка отмеченных). Сегменты старого «скана
атлетов» удалены (линия 2.x: лента «Атлеты дня», athletes_ribbon.py).

Методы приложения - в ScanMarksMixin (FreestyleParserApp наследует его).
Mixin опирается на атрибуты и методы приложения: output_folder,
processing_params, candidates/_candidates_lock, attempts_scrollable_frame,
TILE_W/TILE_H
и _fit_photo/_thumb_photo (AttemptsGridMixin), log, _attach_tooltip,
_after_worker_ui, _save_attempt_still, _cut_attempt_now,
_estimate_output_bytes и др.

Обработка с воркерами (process_*) - в processing_run.py.
"""

import logging
import os
import re
import threading
import time
import tkinter as tk
import traceback
from tkinter import messagebox

import yaml
from PIL import Image, ImageTk

import i18n
import ribbon_model as rm
from player import VideoPreviewPopup
from utils import zones_duplicate



def _box_list(box):
    """Рамка (4 доли кадра) -> список float для candidates.yaml; None -
    нет или не та форма."""
    try:
        b = [round(float(v), 4) for v in box]
    except (TypeError, ValueError):
        return None
    return b if len(b) == 4 else None

class ScanMarksMixin:
    """Кандидаты ручного скана (см. docstring модуля)."""

    # === Кандидаты ручного скана (разметки попыток) ===

    def on_candidate_found(self, attempt):
        """Callback сканирования (вызывается из рабочего потока): запоминаем кандидата.
        Ничего не режем - только микропревью и запись в состояние.
        Кандидаты, пересекающиеся с уже найденными, пропускаются."""
        split = bool((getattr(self, 'processing_params', None) or {})
                     .get('split_athletes', 1.0))
        with self._candidates_lock:
            for c in self.candidates:
                if c['file'] == attempt.source_video and \
                        zones_duplicate(c['start'], c['end'],
                                        attempt.start, attempt.end, split):
                    return self.processing  # дубль области - пропускаем
            # max+1, а не len+1: после очистки ненарезанных номер не должен
            # совпасть с оставшимися (иначе перезапишется их cand_NNN.jpg)
            idx = max((self._candidate_num(c) for c in self.candidates),
                      default=0) + 1
            thumb_path = os.path.join(self.output_folder, f"cand_{idx:03d}.jpg")
            cand = {
                'file': attempt.source_video,
                'start': float(attempt.start),
                'end': float(attempt.end),
                'thumb_t': float(attempt.thumb_t) if attempt.thumb_t is not None else None,
                'thumbnail': thumb_path,
                # рамка атлета попытки на кадре превью - кроп карточки ленты
                'thumb_box': _box_list(getattr(attempt, 'thumb_box', None)),
                'num': idx,
                'selected': True,
                'status': 'pending',
            }
            self.candidates.append(cand)
        # профиль атлета разметки по треку (athletes_enabled) - для ленты
        # «Атлеты дня» до нарезки; при нарезке переходит в attempt_profiles
        if getattr(attempt, 'profile', None) is not None:
            self.attribution.set_candidate_profile(attempt.source_video,
                                                   attempt.start, attempt.profile)
        # стоп-кадр - вне лока (ffmpeg-seek по исходнику, доли секунды):
        # единая логика превью - кадр, где атлет ближе всего к центру ROI
        if not self._save_attempt_still(attempt.source_video, thumb_path,
                                        self._still_time(attempt),
                                        self._active_slowmo_factor):
            with self._candidates_lock:
                cand['thumbnail'] = None
        self.need_update_attempts = True
        self.log(i18n.tr("Разметка #{idx}: {file} "
                         "{start:.1f}s..{end:.1f}s", idx=idx,
                         file=os.path.basename(attempt.source_video),
                         start=attempt.start, end=attempt.end))
        return self.processing

    def _candidate_key(self, cand):
        return (cand['file'], round(cand['start'], 2))

    def _candidate_num(self, cand):
        """Номер кандидата для показа (#003): из cand['num'], для старых
        записей candidates.yaml - из имени превью cand_NNN.jpg."""
        num = int(cand.get('num') or 0)
        if not num:
            m = re.search(r'cand_(\d+)',
                          os.path.basename(cand.get('thumbnail') or ''))
            num = int(m.group(1)) if m else 0
        return num

    def _candidate_title(self, cand):
        """Заголовок окна плеера кандидата: исходник, номер, диапазон, длительность"""
        stem = os.path.splitext(os.path.basename(cand['file']))[0]
        dur = max(0.0, float(cand['end']) - float(cand['start']))
        return (f"{stem} · #{self._candidate_num(cand):03d} · "
                f"{cand['start']:.0f}–{cand['end']:.0f}s · {dur:.0f}с")

    def on_candidate_checkbox_change(self, cand, var):
        cand['selected'] = var.get()
        self.update_cut_button_state()
        self.save_candidates()
        self._ribbon_refresh_checks()

    def _make_cut_button(self, parent):
        """Кнопка «✂️ Нарезать» в заголовке секции разметок: пересоздаётся
        при каждой перерисовке сетки (родитель-сепаратор уничтожается)."""
        self.button_cut_selected = tk.Button(
            parent, text=i18n.tr("✂️ Нарезать"),
            command=self.cut_selected_candidates, state=tk.DISABLED,
            relief=tk.RAISED, bd=2, bg="#dff0d8", activebackground="#c8e6c9",
            font=('Arial', 10, 'bold'), padx=8, pady=2)
        self.button_cut_selected.pack(side=tk.LEFT, padx=(10, 2))
        self._attach_tooltip(self.button_cut_selected,
                             i18n.tr("Нарезать отмеченные разметки в видеофайлы"))
        self.update_cut_button_state()

    def update_cut_button_state(self):
        """Обновляет кнопку нарезки выбранных кандидатов: количество и примерный объём выхлопа"""
        btn = getattr(self, 'button_cut_selected', None)
        if btn is None or not btn.winfo_exists():
            return
        with self._candidates_lock:
            selected = [c for c in self.candidates
                        if c['status'] == 'pending' and c.get('selected')]
        n = len(selected)
        # компактный текст: панель попыток узкая, длинная подпись обрезается
        text = i18n.tr("✂️ Нарезать")
        if n > 0:
            srcs = [self._cut_item_source(c) for c in selected]
            if not any(f and os.path.exists(f) for f in srcs):
                btn.config(state=tk.DISABLED, text=i18n.tr("✂️ Нет исходников"))
                return
            try:
                start_pad = self.processing_params['attempt_start_padding']
                end_pad = self.processing_params['attempt_end_padding']
                scan_interval = float(self.processing_params.get('scan_interval', 2.5))
                margin = scan_interval + 1.0  # как в _cut_candidates_thread
                total = sum(self._estimate_output_bytes(
                    c['file'], c['end'] - c['start'] + start_pad + end_pad + margin)
                    for c in selected)
                text = i18n.tr("✂️ Нарезать ({n}) ≈{size}", n=n,
                               size=self._fmt_size(total)) if total > 0 \
                    else i18n.tr("✂️ Нарезать ({n})", n=n)
            except Exception:
                text = i18n.tr("✂️ Нарезать ({n})", n=n)
            btn.config(state=tk.NORMAL, text=text)
        else:
            btn.config(state=tk.DISABLED, text=text)

    def _cut_item_source(self, it):
        """Абсолютный путь исходника разметки ('file' - уже абсолютный)."""
        src = it.get('source') or it.get('file') or ''
        return self.get_absolute_path(src) if src else ''

    def cut_selected_candidates(self):
        """Нарезает выбранных кандидатов (прямой remux). Может запускаться
        во время сканирования."""
        with self._candidates_lock:
            selected = [c for c in self.candidates
                        if c['status'] == 'pending' and c.get('selected')]
        if not selected:
            messagebox.showwarning(i18n.tr("Предупреждение"), i18n.tr("Не выбрано ни одной разметки"))
            return
        if self.cut_running:
            return
        # Слоумо берём из чекбокса именно сейчас (а не из прошлого запуска
        # "Обработать"), чтобы нарезка кандидатов учитывала его.
        self._active_slowmo_factor = self._ui_slowmo_factor()
        self.cut_running = True
        self.processing = True
        self._lock_run_buttons()
        self._progress_percent = 0.0
        self.progress_var.set(0)
        self.log(i18n.tr("Нарезка {n} разметок, слоумо "
                         "{slowmo}", n=len(selected),
                         slowmo=(i18n.tr("1/{f}", f=self._active_slowmo_factor)
                                 if self._active_slowmo_factor > 1 else i18n.tr("нет"))))
        threading.Thread(target=self._cut_candidates_thread,
                         args=(selected,), daemon=True).start()

    def _cut_candidates_thread(self, selected):
        """Нарезка выбранных разметок: границы от единого
        кейфрейм-детектора скана, прямой remux с preroll/padding. Отдельной
        точной стадии больше нет - детектор один, границы уже точные."""
        t0 = time.time()
        try:
            start_pad = float(self.processing_params.get('attempt_start_padding', 2))
            end_pad = float(self.processing_params.get('attempt_end_padding', 0.5))
            # окна уже нарезанных разметок (включая прошлые запуски) - чтобы
            # не нарезать дубль
            with self._candidates_lock:
                cut_windows = [(c['file'], c['start'], c['end'])
                               for c in self.candidates if c['status'] == 'cut']
            items = [('cand', c) for c in selected]
            items.sort(key=lambda kv: (self._cut_item_source(kv[1]),
                                       float(kv[1].get('start', 0))))
            number = self._next_attempt_number()
            store = self._load_profile_store()
            cut, skipped = 0, 0
            total = len(items)
            from splitter import AttemptInfo
            for i, (kind, it) in enumerate(items):
                if not self.processing:
                    remaining = total - i
                    self.log(i18n.tr("Нарезка остановлена: обработано {done} из {total}, "
                                     "осталось {remaining}. Повторный запуск "
                                     "«Нарезать» продолжит с того же места.",
                                     done=i, total=total, remaining=remaining),
                             logging.WARNING)
                    break
                src = self._cut_item_source(it)
                start = float(it.get('start', 0))
                end = float(it.get('end', 0))
                if any(f == src and max(s, start) < min(e, end)
                       for f, s, e in cut_windows):
                    self.log(i18n.tr("[{i}/{total}, осталось {left}] Разметка "
                                     "{file} {start:.1f}s..{end:.1f}s "
                                     "пересекается с уже нарезанной попыткой - пропущен",
                                     i=i + 1, total=total, left=total - i - 1,
                                     file=os.path.basename(src),
                                     start=start, end=end))
                    continue
                thumb_t = float(it.get('thumb_t') or start or 0)
                self.log(i18n.tr("[{i}/{total}, осталось {left}] Нарезка "
                                 "{file} {start:.1f}s..{end:.1f}s",
                                 i=i + 1, total=total, left=total - i - 1,
                                 file=os.path.basename(src), start=start, end=end))
                info = AttemptInfo(src, max(0.0, start - start_pad),
                                   end + end_pad, number, None, None, None, None,
                                   thumb_t=thumb_t)
                if self._cut_attempt_now(info):
                    name = f"{number:04d}.mp4"
                    cut += 1
                    cut_windows.append((src, start, end))
                    it['status'] = 'cut'
                    prof = self.attribution.candidate_profile(src, start)
                    if prof is not None:
                        store[name] = dict(prof)
                    # подтверждённое в ленте «Атлеты дня» имя - на клип
                    self._ribbon_on_cut(src, start, name)
                else:
                    skipped += 1
                number += 1
                self.save_candidates()
            self._save_profile_store(store)
            self.log(i18n.tr("Нарезка завершена: {cut} нарезано, {skip} пропущено "
                             "за {sec:.0f}с", cut=cut, skip=skipped,
                             sec=time.time() - t0))
        except Exception as e:
            self.log(i18n.tr("Ошибка нарезки разметок: {err} {trace}", err=e,
                             trace=traceback.format_exc()), logging.ERROR)
        finally:
            self.cut_running = False
            self.processing = self.scan_running
            still_busy = self.processing
            self.need_update_attempts = True
            self.post_ui(lambda: self._after_worker_ui(still_busy))

    def clear_pending_candidates(self):
        """Удаляет всех неподтверждённых (ненарезанных) кандидатов - для чистого
        пересканирования с нуля. Уже нарезанные не трогаются."""
        if self.cut_running:
            messagebox.showinfo(i18n.tr("Разметки попыток"), i18n.tr("Дождитесь завершения нарезки"))
            return
        with self._candidates_lock:
            pending = [c for c in self.candidates if c['status'] == 'pending']
            if not pending:
                messagebox.showinfo(i18n.tr("Разметки попыток"), i18n.tr("Нет разметок для очистки"))
                return
            if not messagebox.askyesno(i18n.tr("Подтверждение"),
                                       i18n.tr("Удалить {n} разметок (ненарезанных)?", n=len(pending))):
                return
            for cand in pending:
                thumb = cand.get('thumbnail')
                if thumb and os.path.exists(thumb):
                    try:
                        os.remove(thumb)
                    except OSError:
                        pass
            self.candidates = [c for c in self.candidates if c['status'] != 'pending']
        self.candidate_vars = {}
        self.save_candidates()
        self.update_cut_button_state()
        self.update_attempt_thumbnails()
        self._render_file_list()
        self.log(i18n.tr("Разметки очищены (удалено {n})", n=len(pending)))

    def save_candidates(self):
        """Сохраняет кандидатов в candidates.yaml (потокобезопасно)"""
        with self._candidates_lock:
            if not self.candidates_file:
                return
            data = {'candidates': [
                {'file': c['file'], 'start': c['start'], 'end': c['end'],
                 'thumb_t': c.get('thumb_t'),
                 'thumbnail': self.get_relative_path(c['thumbnail'])
                 if c.get('thumbnail') else None,
                 'num': c.get('num'),
                 'selected': bool(c.get('selected')),
                 'status': c['status'],
                 **({'thumb_box': c['thumb_box']} if c.get('thumb_box') else {})}
                for c in self.candidates]}
        try:
            os.makedirs(os.path.dirname(self.candidates_file), exist_ok=True)
            with open(self.candidates_file, 'w', encoding='utf-8') as f:
                yaml.dump(data, f, allow_unicode=True)
        except Exception as e:
            self.log(i18n.tr("Ошибка сохранения разметок: {err}", err=e))

    def load_candidates(self):
        """Загружает кандидатов из candidates.yaml"""
        self.candidates = []
        self.candidate_vars = {}
        if self.candidates_file and os.path.exists(self.candidates_file):
            try:
                with open(self.candidates_file, 'r', encoding='utf-8') as f:
                    data = yaml.safe_load(f) or {}
                for c in data.get('candidates') or []:
                    thumb = c.get('thumbnail')
                    if thumb and not os.path.isabs(thumb):
                        thumb = os.path.join(self.output_folder, thumb)
                    if not thumb or not os.path.exists(thumb):
                        continue
                    self.candidates.append({
                        'file': self.get_absolute_path(c.get('file', '')),
                        'start': float(c.get('start', 0)),
                        'end': float(c.get('end', 0)),
                        'thumb_t': float(c['thumb_t']) if c.get('thumb_t') is not None else None,
                        'thumbnail': thumb,
                        'thumb_box': _box_list(c.get('thumb_box')),
                        'num': int(c.get('num') or 0),
                        'selected': bool(c.get('selected')),
                        'status': c.get('status', 'pending'),
                    })
            except Exception as e:
                self.log(i18n.tr("Ошибка загрузки разметок: {err}", err=e))

    def _select_all_pending(self, select):
        """Выбрать все / снять все по ненарезанным кандидатам ручного скана."""
        with self._candidates_lock:
            for c in self.candidates:
                if c['status'] == 'pending':
                    c['selected'] = bool(select)
        self.need_update_attempts = True
        self.update_cut_button_state()

    def show_candidate_video(self, cand):
        """Двойной клик по кандидату: видео из оригинала с позиции кандидата
        (встроенный плеер, hotkeys, Esc). Фотопревью остаётся на правый клик."""
        src = self.get_absolute_path(cand.get('file', ''))
        if not cand.get('file') or not os.path.exists(src):
            messagebox.showinfo(i18n.tr("Превью"), i18n.tr("Исходный файл не найден"))
            return
        factor = self._preview_slowmo_factor()
        start_real = max(0.0, float(cand.get('start', 0)) - 1.0)
        # пауза в конце попытки (+запас на выбег)
        interval = (start_real,
                    float(cand.get('end', 0))
                    + float(self.processing_params.get('attempt_end_padding', 0.5)))
        title = self._candidate_title(cand)
        VideoPreviewPopup(self, src,
                          start_real * factor if factor > 1 else start_real,
                          title,
                          factor=factor, interval=interval,
                          clip_bytes=self._estimate_output_bytes(src, interval[1] - interval[0]),
                          cand=cand)

    def show_candidate_preview(self, cand):
        """Превью кандидата в сохранённом (полном) размере - попапом.
        Закрывается кликом или Esc."""
        thumb = cand.get('thumbnail')
        if not thumb or not os.path.exists(thumb):
            messagebox.showinfo(i18n.tr("Превью"), i18n.tr("Превью разметки не найдено"))
            return
        try:
            img = Image.open(thumb)
        except Exception as e:
            self.log(i18n.tr("Не удалось открыть превью: {err}", err=e))
            return
        # Не выходим за пределы экрана
        max_w = self.root.winfo_screenwidth() - 80
        max_h = self.root.winfo_screenheight() - 120
        if img.width > max_w or img.height > max_h:
            img = img.copy()
            img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        top = tk.Toplevel(self.root)
        stem = os.path.splitext(os.path.basename(cand['file']))[0]
        top.title(f"{stem} {cand['start']:.0f}–{cand['end']:.0f}s")
        photo = ImageTk.PhotoImage(img)
        label = tk.Label(top, image=photo, cursor="hand2")
        label.image = photo
        label.pack()
        top.resizable(False, False)
        for seq in ('<Button-1>', '<Escape>', '<Return>'):
            top.bind(seq, lambda e: top.destroy())
        label.focus_set()
        top.grab_set()

    def _render_pending_candidates(self, next_row, max_cols):
        """Кандидаты ручного режима (ещё не нарезанные) под сеткой попыток:
        заголовок блока в ряду next_row, плитки - ниже. Возвращает
        (pending, следующий свободный ряд)."""
        pending = [c for c in self.candidates if c['status'] == 'pending']
        self.candidate_vars.clear()
        all_pending = pending
        # фильтр по карточке ленты «Атлеты дня»: только её разметки,
        # самые непохожие на группу - первыми
        order = self.ribbon_filter_keys() if hasattr(self, 'ribbon_filter_keys') else None
        if order is not None:
            by_key = {rm.cand_key(c['file'], c['start']): c for c in pending}
            pending = [by_key[k] for k in order if k in by_key]
        if pending:
            sep_frame = tk.Frame(self.attempts_scrollable_frame)
            sep_frame.grid(row=next_row, column=0, columnspan=max_cols, pady=(12, 2))
            tk.Label(sep_frame,
                     text=i18n.tr("—— Разметки попыток ({n}): снимите галочки с ненужных ——",
                                  n=len(pending)),
                     fg="#555555").pack(side=tk.LEFT)
            # Очистка ненарезанных кандидатов (для пересканирования с нуля)
            clear_btn = tk.Button(sep_frame, text="🧹", width=3, bd=1,
                                  command=self.clear_pending_candidates)
            clear_btn.pack(side=tk.LEFT, padx=8)
            self._attach_tooltip(clear_btn, i18n.tr("Удалить все ненарезанные разметки\n"
                                                    "(пересканировать с нуля)"))
            tk.Button(sep_frame, text="☑", width=3, bd=1,
                      command=lambda: self._select_all_pending(True)).pack(side=tk.LEFT, padx=2)
            tk.Button(sep_frame, text="☐", width=3, bd=1,
                      command=lambda: self._select_all_pending(False)).pack(side=tk.LEFT, padx=2)
            self._make_cut_button(sep_frame)
            # плитки - в своём контейнере: в общей сетке панели широкий
            # блок ленты (columnspan) заставлял Tk пересчитывать раскладку
            # всех плиток разметок (секунды на 100+ разметок)
            cont = tk.Frame(self.attempts_scrollable_frame)
            cont.grid(row=next_row + 1, column=0, columnspan=max_cols, sticky='w')
            crow, ccol = 0, 0
            for cand in pending:
                frame = tk.Frame(cont)
                frame.grid(row=crow, column=ccol, padx=5, pady=5)

                img_label = None
                thumb = cand.get('thumbnail')
                if thumb and os.path.exists(thumb):
                    try:
                        photo = self._thumb_photo(thumb)   # кэш: без повторного ресайза
                        img_label = tk.Label(frame, image=photo)
                        img_label.image = photo
                        img_label.pack()
                    except Exception as e:
                        self.log(i18n.tr("Ошибка превью разметки: {err}", err=e))

                name_frame = tk.Frame(frame)
                name_frame.pack()

                var = tk.BooleanVar(value=bool(cand.get('selected')))
                checkbox = tk.Checkbutton(name_frame, variable=var,
                                          command=lambda c=cand, v=var: self.on_candidate_checkbox_change(c, v))
                checkbox.pack(side=tk.LEFT, padx=(0, 5))

                # Компактная подпись: номер кандидата + длительность;
                # исходник и диапазон секунд - в тултипе
                stem = os.path.splitext(os.path.basename(cand['file']))[0]
                num = self._candidate_num(cand)
                est = self._estimate_output_bytes(
                    cand['file'],
                    cand['end'] - cand['start'] + self.processing_params['attempt_start_padding']
                    + self.processing_params['attempt_end_padding']
                    + float(self.processing_params.get('scan_interval', 2.5)) + 1.0)
                size_txt = f" ≈{self._fmt_size(est)}" if est > 0 else ""
                src_missing = not cand.get('file') or \
                    not os.path.exists(self.get_absolute_path(cand['file']))
                if src_missing:
                    size_txt += i18n.tr("  (нет исходника)")
                dur = max(0.0, float(cand['end']) - float(cand['start']))
                name_label = tk.Label(name_frame,
                                      text=i18n.tr("#{num} · {dur:.0f}с",
                                                   num=num, dur=dur) + size_txt,
                                      fg='#d32f2f' if src_missing else None)
                name_label.pack(side=tk.LEFT)
                cand_tip = i18n.tr("{file} · {start:.0f}–{end:.0f}с",
                                   file=stem, start=cand['start'], end=cand['end'])
                self._attach_tooltip(name_label, cand_tip)

                # Двойной клик - видео кандидата из оригинала; правый клик - фотопревью
                for w in (img_label, name_label):
                    if w is not None:
                        w.bind('<Double-Button-1>',
                               lambda e, c=cand: self.show_candidate_video(c))
                        w.bind('<Button-3>',
                               lambda e, c=cand: self.show_candidate_preview(c))
                if img_label is not None:
                    self._attach_tooltip(img_label, cand_tip)

                self.candidate_vars[self._candidate_key(cand)] = var

                # связка с карточкой ленты «Атлеты дня»: цвет группы + имя
                ckey = rm.cand_key(cand['file'], cand['start'])
                mark = self.ribbon_mark(ckey) if hasattr(self, 'ribbon_mark') else None
                if mark is not None:
                    text, _fg, font, color = mark
                    warn = self.ribbon_warning(ckey)
                    mlabel = tk.Label(frame, text=f"■ {text}" + (" ⚠" if warn else ""),
                                      fg=color, font=font, cursor='hand2')
                    mlabel.pack()
                    mlabel.bind('<Button-1>', lambda e, k=ckey: self._single_menu(e, k, 'cands'))
                    tip = i18n.tr("Атлет разметки (цвет - группа в ленте «Атлеты дня»).\n"
                                  "Клик - подтвердить или сменить для этой разметки.")
                    self._attach_tooltip(mlabel, f"⚠ {warn}\n\n{tip}" if warn else tip)
                if order is not None:
                    self.ribbon_tile_check(frame, ckey)

                ccol += 1
                if ccol >= max_cols:
                    ccol = 0
                    crow += 1

            next_row = next_row + 2
        return all_pending, next_row
