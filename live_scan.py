"""Live-скан и разметки под сеткой попыток: режим «Просмотр без
сохранения» (скан без записи на диск, live-попытки в памяти, плеер,
сохранение отмеченных), кандидаты ручного скана (состояние, candidates.yaml,
плитки, нарезка отмеченных) и сегменты скана атлетов (плитки, выбор,
догенерация превью). Вынесено из app.py без изменения поведения.

Методы приложения - в LiveScanMixin (FreestyleParserApp наследует его).
Mixin опирается на атрибуты и методы приложения: output_folder,
processing_params, live_attempts/_live_lock, candidates/_candidates_lock,
athlete_segments/selected_segments, attempts_scrollable_frame, TILE_W/TILE_H
и _fit_photo/_thumb_photo (AttemptsGridMixin), log, _attach_tooltip,
_start_worker, _after_worker_ui, _save_attempt_still, _remux_clip,
_cut_attempt_now, _estimate_output_bytes и др.

Атрибуция атлетов (чип/подтверждение сегмента, confirm_segment,
_on_segment_select, обёртки _registry_*/_segments_*/_auto_assign_*) и
обработка с воркерами (process_*) остаются в app.py.
"""

import logging
import os
import re
import shutil
import threading
import time
import tkinter as tk
import traceback
from tkinter import messagebox

import yaml
from PIL import Image, ImageTk

import i18n
from player import VideoPreviewPopup, _live_num_str


class LiveScanMixin:
    """Live-скан, кандидаты и сегменты скана (см. docstring модуля)."""

    # === Режим «Просмотр без сохранения» (live-скан) ===

    def start_live_preview(self):
        """Запуск скана без сохранения: попытки живут в памяти, просмотр
        в плеере, сохранение - по кнопкам/хоткеям плеера."""
        self._sync_params_from_ui()
        self.save_processing_config()
        if not self.selected_files:
            messagebox.showwarning(i18n.tr("Предупреждение"), i18n.tr("Сначала выберите файлы для обработки"))
            return
        if not self._available_sources():
            messagebox.showwarning(i18n.tr("Предупреждение"),
                                   i18n.tr("Исходные видео не найдены на диске - "
                                           "подключите носитель с тренировкой"))
            return
        if not self.roi:
            messagebox.showwarning(i18n.tr("Предупреждение"), i18n.tr("Сначала выберите область интереса"))
            return
        with self._live_lock:
            self.live_attempts = []
        self._live_player_opened = False
        self._live_next_num = self._next_attempt_number()
        self.processing = True
        self._active_slowmo_factor = self._ui_slowmo_factor()
        # Грубый скан сэмплами раз в scan_interval (splitter.py, быстрый) -
        # для всех режимов (эмбеддинги в live-режиме всё равно никуда не идут)
        coarse = True
        self.button_process.config(state=tk.DISABLED)
        self.button_stop.config(state=tk.NORMAL)
        self._progress_percent = 0.0
        self.progress_var.set(0)
        self.log(i18n.tr("Просмотр без сохранения ({mode}): "
                         "сканирую {n} файл(ов), "
                         "нумерация попыток с {start}",
                         mode=(i18n.tr("грубый скан") if coarse else i18n.tr("точный сплиттер")),
                         n=len(self.selected_files),
                         start=_live_num_str(self._live_next_num)))
        self._start_worker(self._live_scan_worker_coarse if coarse
                           else self._live_scan_worker)

    def _live_scan_worker_coarse(self):
        """Грубый скан (галочка «Определять атлетов» выключена).
        Тот же движок, что ручной скан кандидатов: сэмплы раз в scan_interval
        секунд, YOLO с пониженным порогом, без эмбеддингов и точной доводки.
        Найденные интервалы регистрируются как live-попытки."""
        t0 = time.time()
        try:
            from splitter import process_video
            factor = self._active_slowmo_factor

            def on_found(attempt):
                return self._live_found_coarse(attempt, factor)

            process_video(self.selected_files, self.roi, on_found, 1,
                          params=self.processing_params,
                          progress_callback=self.on_processing_progress,
                          should_continue=lambda: self.processing,
                          slowmo_factor=factor,
                          scan_mode=True,
                          log_fn=self.log)
            # NB: файлы НЕ помечаем processed - ничего не сохранено
            with self._live_lock:
                n_total = len(self.live_attempts)
            self.log(i18n.tr("Грубый скан завершён за {t:.1f}с: "
                             "найдено попыток {n} (интервалы неточные ±{interval:.1f}с)",
                             t=time.time() - t0, n=n_total,
                             interval=self.processing_params.get('scan_interval', 2.5)))
        except Exception as e:
            self.log(i18n.tr("Ошибка грубого скана просмотра: {err} {trace}", err=e,
                             trace=traceback.format_exc()), logging.ERROR)
        finally:
            self.processing = False
            self.root.after(0, lambda: self._after_worker_ui(False))
            self.root.after(0, self.update_attempt_thumbnails)

    def _live_found_coarse(self, attempt, factor):
        """Callback грубого скана: AttemptInfo -> live-попытка.
        Возвращает should_continue."""
        if not self.processing:
            return False
        if attempt.source_video not in self.selected_files:
            return self.processing
        with self._live_lock:
            num = self._live_next_num
            self._live_next_num += 1
            la = {'num': num,
                  'file': attempt.source_video,
                  'start': float(attempt.start),
                  'end': float(attempt.end),
                  'thumb_t': self._still_time(attempt),
                  'thumb': None,
                  'saved': False}
            thumb_path = os.path.join(self.output_folder, f"live_{num:04d}.jpg")
            la['thumb'] = thumb_path
            self.live_attempts.append(la)
        if not self._save_attempt_still(attempt.source_video, thumb_path,
                                        la['thumb_t'], factor):
            la['thumb'] = None
        self.need_update_attempts = True
        self.log(i18n.tr("  Попытка {attempt}: {file} "
                         "{start:.1f}с..{end:.1f}с (грубый скан, не сохранена)",
                         attempt=_live_num_str(num),
                         file=os.path.basename(attempt.source_video),
                         start=la['start'], end=la['end']))
        self.root.after(0, self._maybe_open_live_player)
        return self.processing

    def _live_scan_worker(self):
        """Скан выбранных файлов сплиттером попыток БЕЗ нарезки.
        Найденные попытки: thumb live_NNNN.jpg + запись в self.live_attempts."""
        t0 = time.time()
        try:
            import attempts_v2
            roi_bbox = self._roi_bbox_percentages()
            factor = self._active_slowmo_factor
            for file_index, video_path in enumerate(self.selected_files):
                if not self.processing:
                    break
                base = os.path.splitext(os.path.basename(video_path))[0]
                self.log(i18n.tr("[{i}/{n}] "
                                 "Поиск попыток: {file} ...", i=file_index + 1,
                                 n=len(self.selected_files),
                                 file=os.path.basename(video_path)))
                self._log_source_diagnostics(video_path)
                f_t0 = time.time()
                f_size = 0
                try:
                    f_size = os.path.getsize(video_path)
                except OSError:
                    pass
                tmp_dir = os.path.join(self.output_folder, f".attempts_tmp_{base}")

                def on_found(r, src_path=video_path):
                    return self._live_found_attempt(src_path, r, factor)

                try:
                    pstats = {}
                    attempts_v2.process_video(
                        video_path, tmp_dir, roi=roi_bbox,
                        should_continue=lambda: self.processing,
                        stats_out=pstats,
                        slowmo_factor=factor,
                        min_pause=float(self.processing_params.get('min_pause_duration', 2.5)),
                        min_attempt_duration=float(self.processing_params.get('min_attempt_duration', 3.0)),
                        reid_embed_rate=float(self.processing_params.get('reid_embed_rate', 5)),
                        attempt_found_cb=on_found,
                        log_cb=self.log,
                        progress_cb=lambda fi, tf, fi_=file_index, nf=len(self.selected_files):
                            self.on_processing_progress(fi_, nf, fi, tf))
                except Exception as e:
                    self.log(i18n.tr("Ошибка скана {file}: {err}", file=base, err=e), logging.ERROR)
                    continue
                finally:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                self._log_file_done(base, f_size, f_t0)
            # NB: файлы НЕ помечаем processed - ничего не сохранено,
            # пользователь может потом нарезать их обычным режимом
            with self._live_lock:
                n_total = len(self.live_attempts)
            self.log(i18n.tr("Просмотр без сохранения завершён за {t:.1f}с: "
                             "найдено попыток {n} (сохранено пока не было)",
                             t=time.time() - t0, n=n_total))
        except Exception as e:
            self.log(i18n.tr("Ошибка режима просмотра: {err} {trace}", err=e,
                             trace=traceback.format_exc()), logging.ERROR)
        finally:
            self.processing = False
            self.root.after(0, lambda: self._after_worker_ui(False))
            self.root.after(0, self.update_attempt_thumbnails)

    def _live_found_attempt(self, src_path, r, factor):
        """Callback сплиттера: регистрируем попытку в памяти + thumb.
        Возвращает should_continue."""
        if not self.processing:
            return False
        # thumb: кадр, где атлет ближе всего к центру ROI (для плитки панели)
        thumb_t = r.get('thumb_t') or r['start']
        with self._live_lock:
            num = self._live_next_num
            self._live_next_num += 1
            la = {
                'num': num,
                'file': src_path,
                'start': float(r['start']),
                'end': float(r['end']),
                'thumb_t': float(thumb_t),
                'thumb': os.path.join(self.output_folder, f"live_{num:04d}.jpg"),
                'saved': False,
            }
            self.live_attempts.append(la)
        if not self._save_attempt_still(src_path, la['thumb'], thumb_t, factor):
            la['thumb'] = None
        self.need_update_attempts = True
        self.log(i18n.tr("  Попытка {attempt}: {start:.1f}-{end:.1f}с "
                         "(не сохранена, смотрим в плеере)",
                         attempt=_live_num_str(num), start=r['start'], end=r['end']))
        self.root.after(0, self._maybe_open_live_player)
        return self.processing

    def _maybe_open_live_player(self):
        """Автооткрытие плеера на первой найденной попытке (один раз за скан)."""
        if self._live_player_opened:
            return
        with self._live_lock:
            if not self.live_attempts:
                return
            self._live_player_opened = True
        try:
            self.open_live_attempt(0)
        except Exception as e:
            self.log(i18n.tr("Не удалось открыть плеер: {err}", err=e), logging.ERROR)

    def open_live_attempt(self, idx):
        """Открыть плеер на попытке live_attempts[idx] (по двойному клику тоже)."""
        with self._live_lock:
            if not (0 <= idx < len(self.live_attempts)):
                return
            la = self.live_attempts[idx]
        view_start = max(0.0, la['start'] - float(self.processing_params.get('attempt_start_padding', 2)))
        title = (i18n.tr("Попытка {attempt} · клип {start:.0f}–{end:.0f}с "
                         "— просмотр без сохранения",
                         attempt=_live_num_str(la['num']), start=la['start'], end=la['end']))
        # плеер сам пересчитает границы через _load_live_entry; здесь только файл
        self._preview_popup = VideoPreviewPopup(
            self, la['file'], view_start * self._active_slowmo_factor,
            title, factor=self._active_slowmo_factor, attempt=None,
            live=True, live_index=idx)

    def save_live_attempt(self, la):
        """Сохранение live-попытки на диск (из кнопок/хоткеев плеера). True - успех."""
        with self._live_lock:
            if la.get('saved'):
                return True
        src = la['file']
        if not os.path.exists(src):
            self.log(i18n.tr("Исходник не найден: {file}", file=src), logging.ERROR)
            return False
        num = la['num']
        start_pad = float(self.processing_params.get('attempt_start_padding', 2))
        end_pad = float(self.processing_params.get('attempt_end_padding', 0.5))
        preroll = max(0.0, la['start'] - start_pad)
        duration = la['end'] - preroll + end_pad
        output_file = os.path.join(self.output_folder, f"{num:04d}.mp4")
        if os.path.exists(output_file):
            self.log(i18n.tr("{attempt} уже есть на диске - пропускаю", attempt=_live_num_str(num)))
            la['saved'] = True
            self.need_update_attempts = True
            return True
        slowmo = self._active_slowmo_factor
        if not self._remux_clip(src, preroll, duration, output_file, slowmo,
                                i18n.tr("попытка {attempt} (из плеера)", attempt=_live_num_str(num))):
            return False
        # jpg: live-превью уже снят с нужного кадра - копируем
        jpg_out = os.path.join(self.output_folder, f"{num:04d}.jpg")
        try:
            if la['thumb'] and os.path.exists(la['thumb']):
                shutil.copyfile(la['thumb'], jpg_out)
            else:
                self._save_attempt_still(src, jpg_out,
                                         la.get('thumb_t') or la['start'], slowmo)
        except Exception as e:
            self.log(i18n.tr("Не удалось сохранить превью {file}: {err}", file=f"{num:04d}.jpg", err=e), logging.WARNING)
        la['saved'] = True
        self.need_update_attempts = True
        self.log(i18n.tr("Попытка {attempt} сохранена: {file}",
                         attempt=_live_num_str(num), file=output_file))
        return True

    def save_selected_live(self):
        """Сохранение отмеченных live-попыток (воркер: remux блокирует)"""
        with self._live_lock:
            live = list(self.live_attempts)
        todo = [la for la in live
                if not la['saved'] and la['num'] in getattr(self, 'live_vars', {})
                and self.live_vars[la['num']].get()]
        if not todo:
            self.log(i18n.tr("Нет отмеченных несохранённых live-попыток"))
            return
        self.log(i18n.tr("Сохраняю {n} live-попыток: ",
                         n=len(todo))
                 + ", ".join(_live_num_str(a['num']) for a in todo))

        def worker():
            ok = 0
            for la in todo:
                if self.save_live_attempt(la):
                    ok += 1
            self.log(i18n.tr("Сохранено {ok} из {n} live-попыток", ok=ok, n=len(todo)))
            self.need_update_attempts = True
            self.root.after(0, self.update_attempt_thumbnails)
        threading.Thread(target=worker, daemon=True).start()

    def _on_live_check_toggle(self, num):
        """Синхронизация queued-флага с чекбоксом (клик по галочке в панели)."""
        var = self.live_vars.get(num)
        with self._live_lock:
            live = list(self.live_attempts)
        for la in live:
            if la['num'] == num and not la['saved']:
                la['queued'] = bool(var and var.get())
                break
        self.need_update_attempts = True

    def _flush_live_saves_if_needed(self):
        """Пакетное сохранение отмеченных live-попыток (вызывается при
        закрытии плеера); если нечего сохранять - молча выходим."""
        with self._live_lock:
            live = list(self.live_attempts)
        todo = [la for la in live
                if not la['saved'] and la['num'] in getattr(self, 'live_vars', {})
                and self.live_vars[la['num']].get()]
        if todo:
            self.save_selected_live()

    def _reset_live_state(self):
        """Тихий сброс live-состояния при смене папки дня (без подтверждений):
        список попыток, чекбоксы, live-плеер. Кандидаты другого дня в панель
        новой папки попадать не должны; сохранённые клипы старой папки не трогаем."""
        with self._live_lock:
            had = bool(self.live_attempts)
            self.live_attempts = []
        if not had:
            return
        self._live_player_opened = False
        self._live_next_num = 1
        self.live_vars = {}
        pop = getattr(self, '_preview_popup', None)
        if pop is not None and getattr(pop, '_live', False) and pop.top.winfo_exists():
            pop._closing = True
            pop.close()
        self.log(i18n.tr("Live-список очищен при смене рабочей папки"))

    def clear_live_attempts(self):
        """Полная очистка live-списка: плитки, превью live_*.jpg, плеер"""
        with self._live_lock:
            n = len(self.live_attempts)
            thumbs = [a['thumb'] for a in self.live_attempts]
        if not n:
            return
        if not messagebox.askyesno(
                i18n.tr("Очистить live-попытки"),
                i18n.tr("Удалить список из {n} попыток?\n"
                        "Сохранённые на диск клипы останутся,\n"
                        "несохранённые - будут потеряны.", n=n)):
            return
        with self._live_lock:
            self.live_attempts = []
        for t in thumbs:
            try:
                if t and os.path.exists(t):
                    os.remove(t)
            except OSError as e:
                self.log(i18n.tr("Не удалось удалить превью {file}: {err}", file=t, err=e), logging.WARNING)
        pop = getattr(self, '_preview_popup', None)
        if pop is not None and getattr(pop, '_live', False) and pop.top.winfo_exists():
            pop.close()
        self._live_player_opened = False
        self.need_update_attempts = True
        self.log(i18n.tr("Live-список очищен ({n} попыток)", n=n))

    def _open_live_by_num(self, num):
        """Двойной клик по live-плитке: открыть плеер на этой попытке"""
        with self._live_lock:
            idx = next((i for i, la in enumerate(self.live_attempts)
                        if la['num'] == num), None)
        if idx is not None:
            self.open_live_attempt(idx)

    def _render_live_tiles(self, next_row, max_cols):
        """Live-попытки (просмотр без сохранения) под сеткой: заголовок
        блока в ряду next_row, плитки - ниже. Возвращает (live,
        следующий свободный ряд)."""
        with self._live_lock:
            live = sorted(self.live_attempts, key=lambda a: a['num'])
        self.live_vars = {}
        if live:
            base_row = next_row
            sep_frame = tk.Frame(self.attempts_scrollable_frame)
            sep_frame.grid(row=base_row, column=0, columnspan=max_cols, pady=(12, 2))
            n_saved = sum(1 for a in live if a['saved'])
            tk.Label(sep_frame,
                     text=i18n.tr("—— Просмотр без сохранения ({n}, "
                                  "сохранено {saved}) ——", n=len(live), saved=n_saved),
                     fg="#555555").pack(side=tk.LEFT)
            save_sel_btn = tk.Button(sep_frame, text=i18n.tr("💾 Сохранить выбранные"),
                                     command=self.save_selected_live)
            save_sel_btn.pack(side=tk.LEFT, padx=8)
            self._attach_tooltip(save_sel_btn,
                                 i18n.tr("Сохранить отмеченные попытки на диск\n"
                                         "(номер = номер в подписи, дырки в нумерации - норма)"))
            clear_live_btn = tk.Button(sep_frame, text="🧹", width=3, bd=1,
                                       command=self.clear_live_attempts)
            clear_live_btn.pack(side=tk.LEFT, padx=4)
            self._attach_tooltip(clear_live_btn,
                                 i18n.tr("Очистить весь список live-попыток\n"
                                         "(на диск ничего не сохранялось, но превью удалятся)"))
            lrow, lcol = base_row + 1, 0
            for i, la in enumerate(live):
                frame = tk.Frame(self.attempts_scrollable_frame)
                frame.grid(row=lrow, column=lcol, padx=5, pady=5)

                img_label = None
                if la['thumb'] and os.path.exists(la['thumb']):
                    try:
                        photo = self._fit_photo(la['thumb'], self.TILE_W, self.TILE_H)
                        img_label = tk.Label(frame, image=photo)
                        img_label.image = photo
                        img_label.pack()
                    except Exception as e:
                        self.log(i18n.tr("Ошибка превью live-попытки: {err}", err=e))

                name_frame = tk.Frame(frame)
                name_frame.pack()
                if not la['saved']:
                    # по умолчанию попытка НЕ помечена на сохранение;
                    # галочку ставит S/A в плеере (queued) или пользователь
                    var = tk.BooleanVar(value=bool(la.get('queued')))
                    self.live_vars[la['num']] = var
                    tk.Checkbutton(name_frame, variable=var,
                                   command=lambda n=la['num']: self._on_live_check_toggle(n)
                                   ).pack(side=tk.LEFT, padx=(0, 4))
                status = f"✓ {_live_num_str(la['num'])}.mp4" if la['saved'] \
                    else (i18n.tr("⏳ к сохранению") if la.get('queued') else i18n.tr("— не сохранена"))
                name_label = tk.Label(
                    name_frame,
                    text=i18n.tr("{num} · клип {start:.0f}–{end:.0f}с {status}",
                                 num=_live_num_str(la['num']),
                                 start=la['start'], end=la['end'], status=status),
                    fg='#2e7d32' if la['saved'] else None)
                name_label.pack(side=tk.LEFT)
                for w in (img_label, name_label):
                    if w is not None:
                        w.bind('<Double-Button-1>',
                               lambda e, n=la['num']: self._open_live_by_num(n))
                lcol += 1
                if lcol >= max_cols:
                    lcol = 0
                    lrow += 1

            next_row = lrow + 1
        return live, next_row

    # === Кандидаты ручного скана (разметки попыток) ===

    def on_candidate_found(self, attempt):
        """Callback сканирования (вызывается из рабочего потока): запоминаем кандидата.
        Ничего не режем - только микропревью и запись в состояние.
        Кандидаты, пересекающиеся с уже найденными, пропускаются."""
        with self._candidates_lock:
            for c in self.candidates:
                if c['file'] == attempt.source_video and \
                        max(c['start'], attempt.start) < min(c['end'], attempt.end):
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
                'num': idx,
                'selected': True,
                'status': 'pending',
            }
            self.candidates.append(cand)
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
        sel_keys = getattr(self, 'selected_segments', set())
        n = len(selected) + len(sel_keys)
        # компактный текст: панель попыток узкая, длинная подпись обрезается
        text = i18n.tr("✂️ Нарезать")
        if n > 0:
            srcs = [self._cut_item_source(c) for c in selected] + \
                [self._cut_item_source(s) for s in self.athlete_segments
                 if s.get('key') in sel_keys]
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
        """Абсолютный путь исходника разметки или сегмента скана. У
        сегмента 'file' - только имя файла (для подписи), полный путь - в
        'source'; у кандидата 'file' - уже абсолютный путь."""
        src = it.get('source') or it.get('file') or ''
        return self.get_absolute_path(src) if src else ''

    def cut_selected_candidates(self):
        """Нарезает выбранных кандидатов (точный анализ) и сегменты скана
        (прямой remux). Может запускаться во время сканирования."""
        with self._candidates_lock:
            selected = [c for c in self.candidates
                        if c['status'] == 'pending' and c.get('selected')]
        selected_segs = [s for s in self.athlete_segments
                         if s.get('key') in self.selected_segments
                         and not s.get('cut_as')]
        if not selected and not selected_segs:
            messagebox.showwarning(i18n.tr("Предупреждение"), i18n.tr("Не выбрано ни одной разметки"))
            return
        if self.cut_running:
            return
        # Слоумо берём из чекбокса именно сейчас (а не из прошлого запуска
        # "Обработать"), чтобы нарезка кандидатов учитывала его.
        self._active_slowmo_factor = self._ui_slowmo_factor()
        self.cut_running = True
        self.processing = True
        self.button_process.config(state=tk.DISABLED)
        self.button_stop.config(state=tk.NORMAL)
        self._progress_percent = 0.0
        self.progress_var.set(0)
        self.log(i18n.tr("Нарезка {n} разметок, слоумо "
                         "{slowmo}", n=len(selected) + len(selected_segs),
                         slowmo=(i18n.tr("1/{f}", f=self._active_slowmo_factor)
                                 if self._active_slowmo_factor > 1 else i18n.tr("нет"))))
        threading.Thread(target=self._cut_candidates_thread,
                         args=(selected, selected_segs), daemon=True).start()

    def _cut_candidates_thread(self, selected, selected_segs=None):
        """Нарезка выбранных разметок и сегментов скана: границы от единого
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
            items = [('cand', c) for c in selected] + \
                [('seg', s) for s in (selected_segs or [])]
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
                    if kind == 'cand':
                        it['status'] = 'cut'
                    else:
                        it['cut_as'] = name
                        prof = self._segment_profiles.get(it.get('key'))
                        if prof is not None:
                            store[name] = {'vest': prof['vest'], 'boat': prof['boat']}
                        athlete = it.get('athlete')
                        if it.get('confirmed') and athlete:
                            lst = self.athlete_mapping.setdefault(athlete, [])
                            if name not in lst:
                                lst.append(name)
                            self.save_athlete_mapping()
                else:
                    skipped += 1
                number += 1
                self.save_candidates()
            self._save_profile_store(store)
            self._save_segments()
            self.log(i18n.tr("Нарезка завершена: {cut} нарезано, {skip} пропущено "
                             "за {sec:.0f}с", cut=cut, skip=skipped,
                             sec=time.time() - t0))
            self.refresh_auto_assignments(store=store)
        except Exception as e:
            self.log(i18n.tr("Ошибка нарезки разметок: {err} {trace}", err=e,
                             trace=traceback.format_exc()), logging.ERROR)
        finally:
            self.cut_running = False
            self.processing = self.scan_running
            still_busy = self.processing
            self.selected_segments.clear()
            self.need_update_attempts = True
            self.need_update_segments = True
            self.root.after(0, lambda: self._after_worker_ui(still_busy))
            self.root.after(0, self.update_athlete_list)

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
                 'status': c['status']}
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
        # пауза в конце попытки (+запас на выбег), как в live-просмотре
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
            crow, ccol = next_row + 1, 0
            for cand in pending:
                frame = tk.Frame(self.attempts_scrollable_frame)
                frame.grid(row=crow, column=ccol, padx=5, pady=5)

                img_label = None
                thumb = cand.get('thumbnail')
                if thumb and os.path.exists(thumb):
                    try:
                        photo = self._fit_photo(thumb, self.TILE_W, self.TILE_H)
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

                ccol += 1
                if ccol >= max_cols:
                    ccol = 0
                    crow += 1

            next_row = crow + 1
        return pending, next_row

    # === Сегменты скана атлетов под сеткой ===

    def _render_scan_segments(self, next_row, max_cols):
        """Сегменты скана атлетов (режим «обзор без сохранения») под
        сеткой: заголовок блока в ряду next_row. Возвращает segs."""
        segs = sorted(self.athlete_segments,
                      key=lambda s: (s.get('file', ''), s.get('start', 0)))
        if segs:
            names = list(self.athlete_mapping)
            names += [n for n in self._registry_banks() if n not in names]
            names += [n for n in self._base_banks() if n not in names]
            filt = self.filter_var.get()
            seg_row = next_row
            sep_frame = tk.Frame(self.attempts_scrollable_frame)
            sep_frame.grid(row=seg_row, column=0, columnspan=max_cols, pady=(12, 2))
            tk.Label(sep_frame,
                     text=i18n.tr("—— Разметки попыток — с атлетами ({n}) ——",
                                  n=len(segs)),
                     fg="#555555").pack(side=tk.LEFT)
            tk.Button(sep_frame, text="☑", width=3, bd=1,
                      command=lambda: self._select_all_segments(True)).pack(side=tk.LEFT, padx=2)
            tk.Button(sep_frame, text="☐", width=3, bd=1,
                      command=lambda: self._select_all_segments(False)).pack(side=tk.LEFT, padx=2)
            self._attach_tooltip(sep_frame,
                                 i18n.tr("Выбрать все / снять все - по видимым с учётом фильтра;\n"
                                         "«Нарезать» режет выбранные сегменты из исходника"))
            missing_thumbs = []
            srow, scol = seg_row + 1, 0
            shown = 0
            for seg in segs:
                if seg.get('cut_as'):
                    continue  # уже нарезан как попытка
                athlete = seg.get('athlete')
                if filt == i18n.tr('Неизвестно') and athlete:
                    continue
                if filt == i18n.tr('На подтверждение') and seg.get('confirmed'):
                    continue
                if filt not in (i18n.tr('Все'), i18n.tr('Неизвестно'),
                                i18n.tr('На подтверждение')) and athlete != filt:
                    continue
                shown += 1
                sframe = tk.Frame(self.attempts_scrollable_frame)
                sframe.grid(row=srow, column=scol, padx=5, pady=5)
                jpg = self._segment_thumb_path(seg)
                photo = None
                if os.path.exists(jpg):
                    try:
                        photo = self._thumb_photo(jpg)
                    except Exception:
                        photo = None
                else:
                    missing_thumbs.append(dict(seg))
                img_label = tk.Label(sframe, image=photo,
                                     width=self.TILE_W, height=self.TILE_H,
                                     text='…' if photo is None else '')
                img_label.image = photo
                img_label.pack()
                # клик - открыть плеер на моменте сегмента
                for w in (img_label,):
                    w.bind('<Button-1>', lambda e, s=seg: self.open_video(
                        s.get('source'), at_real_seconds=s.get('thumb_t')))
                name_frame = tk.Frame(sframe)
                name_frame.pack()
                seg_var = tk.BooleanVar(value=seg.get('key') in self.selected_segments)
                seg_var.trace_add('write', lambda *_a, k=seg.get('key'), v=seg_var:
                                  self._on_segment_check(k, v))
                tk.Checkbutton(name_frame, variable=seg_var).pack(side=tk.LEFT, padx=(0, 3))
                seg_choices = [i18n.tr('— снять'), i18n.tr('➕ Новый / поиск…')] + names
                if seg.get('confirmed'):
                    chip = self._athlete_chip(
                        name_frame, f"{athlete}", seg_choices,
                        lambda ch, s=seg: self._on_segment_select(s, ch),
                        bg='#4caf50')
                elif athlete:
                    chip = self._athlete_chip(
                        name_frame, f"{athlete}", seg_choices,
                        lambda ch, s=seg: self._on_segment_select(s, ch),
                        bg='#ff9800')
                    ok = tk.Label(name_frame, text=f"✓{seg.get('sim', 0) * 100:.0f}%",
                                  bg='#4caf50', fg='white',
                                  font=('Arial', 8, 'bold'), cursor='hand2',
                                  padx=3, pady=1)
                    ok.bind('<Button-1>',
                            lambda e, s=seg, b=athlete: self.confirm_segment(s, b))
                    ok.pack(side=tk.LEFT)
                else:
                    chip = self._athlete_chip(
                        name_frame, None, seg_choices,
                        lambda ch, s=seg: self._on_segment_select(s, ch))
                chip.pack(side=tk.LEFT)
                t0, t1 = seg.get('start', 0.0), seg.get('end', 0.0)
                tk.Label(sframe, font=('Arial', 8), fg='#555',
                         text=f"№{seg.get('num', '?')}  "
                              f"{os.path.splitext(seg.get('file', '?'))[0]}  "
                              f"{int(t0 // 60)}:{t0 % 60:04.1f}–{int(t1 // 60)}:{t1 % 60:04.1f}"
                          ).pack()
                scol += 1
                if scol >= max_cols:
                    scol = 0
                    srow += 1
            if missing_thumbs and not getattr(self, '_seg_thumbs_running', False):
                self._seg_thumbs_running = True
                threading.Thread(target=self._generate_segment_thumbs,
                                 args=(missing_thumbs,), daemon=True).start()
        return segs

    def _segment_thumb_path(self, seg):
        """Файл превью сегмента скана (кадр исходника на thumb_t)."""
        return os.path.join(self.output_folder, f"seg_{seg.get('key', '')}.jpg")

    def _on_segment_check(self, key, var):
        """Галка выбора сегмента для нарезки."""
        if var.get():
            self.selected_segments.add(key)
        else:
            self.selected_segments.discard(key)
        self.update_cut_button_state()

    def _select_all_segments(self, select):
        """Выбрать все / снять все по ВИДИМЫМ сегментам (с учётом фильтра)."""
        filt = self.filter_var.get()
        for seg in self.athlete_segments:
            if seg.get('cut_as'):
                continue
            athlete = seg.get('athlete')
            visible = True
            if filt == i18n.tr('Неизвестно'):
                visible = not athlete
            elif filt == i18n.tr('На подтверждение'):
                visible = not seg.get('confirmed')
            elif filt not in (i18n.tr('Все'), i18n.tr('Неизвестно'),
                              i18n.tr('На подтверждение')):
                visible = athlete == filt
            if not visible:
                continue
            if select:
                self.selected_segments.add(seg.get('key'))
            else:
                self.selected_segments.discard(seg.get('key'))
        self.need_update_attempts = True
        self.update_cut_button_state()

    def _generate_segment_thumbs(self, segs):
        """Фоновая догенерация превью сегментов (кадр исходника на thumb_t):
        ffmpeg-сик по большому MTS - секунды, нельзя на UI-потоке."""
        for seg in segs:
            jpg = self._segment_thumb_path(seg)
            if os.path.exists(jpg):
                continue
            try:
                t = float(seg.get('thumb_t') or seg.get('start') or 0.0)
                self._save_attempt_still(seg.get('source'), jpg, t,
                                         self._active_slowmo_factor)
            except Exception as e:
                self.log(i18n.tr("Ошибка превью сегмента {key}: {err}",
                                 key=seg.get('key', '?'), err=e), logging.WARNING)
        self._seg_thumbs_running = False
        try:
            if self._winfo_exists_safe():
                self.root.after(0, self._refresh_after_thumbs)
        except RuntimeError:
            pass

