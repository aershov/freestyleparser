"""Запуск обработки и воркеры режимов: старт/стоп прогона, воркеры
process_videos (авто: нарезать всё), process_scan (ручной скан разметок),
process_attempts (сохранение попыток), process_athlete_scan (скан
атлетов), нарезка попыток (ffmpeg remux, превью, журнал
attempts_index.yaml), точка продолжения прогона (processing_state.yaml),
прогресс/ETA/место на диске, итоги прогона и оценка скорости режимов
(speed_stats.yaml, пробы). Вынесено из app.py без изменения поведения.

Методы приложения - в ProcessingRunMixin (FreestyleParserApp наследует
его). Mixin опирается на атрибуты и методы приложения: output_folder,
_app_folder, selected_files, roi, processing_params, processing/
scan_running/cut_running, candidates, root, log (diagnostics.py),
_log_source_diagnostics (diagnostics.py), кнопки/прогресс-бар и
_strategy/_mode_label/_ui_slowmo_factor/_strategy_disk_gb/STRATEGY_MODES
(processing_ui.py), _mark_processed/_skip_missing_source/
_available_sources/_is_source_video (day_files.py), on_candidate_found/
save_candidates (scan_marks.py), _save_attempt_still/_still_time/
generate_thumbnail (attempt_media.py), обёртки атрибуции атлетов (app.py).

UI панели обработки (кнопки, стратегии, подсказки) - в processing_ui.py;
логгер и диагностика ffmpeg/исходников - в diagnostics.py.
"""

import datetime
from collections import namedtuple
import logging
import os
import queue
import shutil
import subprocess
import threading
import time
import tkinter as tk
import traceback
from tkinter import messagebox

import cv2
import numpy as np
import yaml

import i18n
from utils import get_ffmpeg_path, get_ffprobe_path, has_audio_stream, zones_duplicate


class _FileDone(namedtuple('_FileDone', 'file_index video_path')):
    """Метка в очереди нарезки: скан файла закончен, после его попыток
    файл можно коммитить в точку продолжения."""


class ProcessingRunMixin:
    """Запуск/остановка обработки, воркеры, нарезка, точка продолжения,
    прогресс и ETA (см. docstring модуля)."""

    # === Итоги прогона и оценка скорости режимов (speed_stats.yaml) ===

    def _log_file_done(self, base, size_bytes, t0):
        """Итог по одному файлу: размер и время разбора."""
        elapsed = max(0, int(time.time() - t0))
        mins, secs = divmod(elapsed, 60)
        self.log(i18n.tr("Файл {file} ({gb:.1f} ГБ) разобран за "
                         "{mins} мин {secs:02d} с",
                         file=base, gb=(size_bytes or 0) / 1e9,
                         mins=mins, secs=secs))

    def _log_processing_summary(self, strategy, files, t0, completed):
        """Итог прогона в лог: тип процессинга, длительность, число файлов."""
        elapsed = max(0, int(time.time() - t0))
        mins, secs = divmod(elapsed, 60)
        state = i18n.tr("завершён") if completed else i18n.tr("ПРЕРВАН")
        self.log(i18n.tr("Итог [{strategy}]: {state}, время {mins} мин {secs:02d} с, "
                 "файлов: {n}", strategy=strategy, state=state, mins=mins,
                 secs=secs, n=len(files)))
        if completed and getattr(self, '_run_mode', None):
            # калибровка оценки времени режима: сек прогона / мин видео
            video_sec = sum(max(self._get_file_duration(f), 0.0) for f in files)
            if video_sec > 60:
                self._record_mode_timing(self._run_mode, video_sec / 60.0, elapsed)

    def _speed_stats_file(self):
        return os.path.join(self._app_folder, 'speed_stats.yaml')

    def _mode_speed_factor(self, mode):
        """Сек прогонa на минуту видео. Приоритет: факт прошлых завершённых
        прогонов -> композиция проб (носитель: декодинг первого файла +
        модель/атрибутика: эталонный ролик) -> встроенная прикидка.
        Возвращает (фактор, источник)."""
        data = {}
        f = self._speed_stats_file()
        if os.path.exists(f):
            try:
                with open(f, encoding='utf-8') as fh:
                    data = yaml.safe_load(fh) or {}
            except Exception:
                data = {}
        s = data.get(mode) or {}
        total_s, total_min = float(s.get('run_seconds', 0)), float(s.get('video_minutes', 0))
        if total_min >= 5:
            return total_s / total_min, i18n.tr("по прошлым прогонам")
        comp = self._probe_data()
        if comp:
            # стоимость сек видео: декодинг файла + YOLO-детекция;
            # все режимы теперь на едином кейфрейм-скане, атлет-режимы
            # добавляют reid-эмбеддинги по сэмплам зон (~x1.5)
            cost = 1.0 / comp['user_rate'] + \
                comp['user_density'] / (comp['ref_rate'] * comp['ref_density'])
            if mode in ('attempts', 'athletes'):
                cost *= 1.5
            factor = 60.0 * cost  # сек прогона на минуту видео
            return factor, i18n.tr("по пробе")
        for code, _l, _d, default_f in self.STRATEGY_MODES:
            if code == mode:
                return default_f, i18n.tr("прикидка")
        return 1.0, i18n.tr("прикидка")

    def _probe_data(self):
        """Компоненты оценки скорости (кэш за сессию, сборка в фоне):
        user_rate/user_density - декодинг I-кадров первого файла (носитель);
        ref_rate/ref_density - полный пайплайн на эталоне (модель);
        reid_sec_per_embed - один OSNet-эмбеддинг (атрибутика)."""
        cache = getattr(self, '_probe_data_val', None)
        if cache is not None:
            return cache
        if getattr(self, '_probe_data_running', False):
            return None
        self._probe_data_running = True

        def _do():
            import splitter
            comp = None
            first = next((f for f in self.selected_files
                          if isinstance(f, str)), None)
            try:
                stream = splitter.probe_stream_rate(first) \
                    if first and not self.processing else None
                model = splitter.probe_model_rate()
                if stream and model and model['rate'] > 0:
                    comp = {
                        'user_rate': stream['rate'],
                        'user_density': max(stream['density'], 0.01),
                        'ref_rate': model['rate'],
                        'ref_density': max(model['density'], 0.01),
                        'reid_sec_per_embed': self._probe_reid_rate(),
                    }
            except Exception as e:
                self.log(i18n.tr("Проба скорости не удалась: {e}", e=e), logging.WARNING)
            self._probe_data_val = comp
            self._probe_data_running = False
            self.post_ui(self._update_strategy_hint)

        threading.Thread(target=_do, daemon=True).start()
        return None

    def _probe_reid_rate(self):
        """Сек на один OSNet-эмбеддинг (atriбутика): 10 прогонов на кадрах
        эталона, кэш за сессию."""
        cached = getattr(self, '_probe_reid_val', None)
        if cached is not None:
            return cached
        try:
            import torch
            import attempts_v2
            ref = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               'assets', 'reference_scan.mp4')
            if not os.path.exists(ref):
                return 0.05
            device = 'mps' if torch.backends.mps.is_available() else 'cpu'
            emb = attempts_v2._get_embedder(device)
            cap = cv2.VideoCapture(ref)
            crops = []
            while len(crops) < 10:
                ok, frame = cap.read()
                if not ok:
                    break
                crops.append(frame)
            cap.release()
            t0 = time.time()
            for c in crops:
                emb.embed(c)
            dt = max(1e-4, (time.time() - t0) / max(1, len(crops)))
            self._probe_reid_val = dt
            return dt
        except Exception as e:
            self.log(i18n.tr("Проба атрибутики не удалась: {e}", e=e), logging.WARNING)
            return 0.05  # консервативная оценка

    def _record_mode_timing(self, mode, video_minutes, run_seconds):
        """Накапливает факт (режим: сек прогона / мин видео) для оценки времени."""
        data = {}
        f = self._speed_stats_file()
        if os.path.exists(f):
            try:
                with open(f, encoding='utf-8') as fh:
                    data = yaml.safe_load(fh) or {}
            except Exception:
                data = {}
        s = data.setdefault(mode, {'run_seconds': 0, 'video_minutes': 0})
        s['run_seconds'] = float(s.get('run_seconds', 0)) + float(run_seconds)
        s['video_minutes'] = float(s.get('video_minutes', 0)) + float(video_minutes)
        tmp = f + '.tmp'
        try:
            with open(tmp, 'w', encoding='utf-8') as fh:
                yaml.safe_dump(data, fh, allow_unicode=True)
            os.replace(tmp, f)
        except Exception as e:
            self.log(f"Ошибка записи speed_stats.yaml: {e}", logging.WARNING)

    # === Журнал нарезанных попыток (папка дня, attempts_index.yaml) ===

    def _attempts_index_file(self):
        return os.path.join(self.output_folder, 'attempts_index.yaml')

    def _load_attempts_index(self):
        """[{number, source, start, end}] - что уже нарезано в этой папке."""
        f = self._attempts_index_file()
        if os.path.exists(f):
            try:
                with open(f, encoding='utf-8') as fh:
                    data = yaml.safe_load(fh) or {}
                return data.get('attempts') or []
            except Exception:
                pass
        return []

    def _record_attempt(self, attempt):
        """Пишет попытку в attempts_index.yaml (атомарно: tmp + replace),
        сразу после успешной вырезки."""
        entries = self._load_attempts_index()
        entries.append({'number': attempt.number,
                        'source': os.path.basename(attempt.source_video),
                        'start': float(attempt.start),
                        'end': float(attempt.end)})
        try:
            tmp = self._attempts_index_file() + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as fh:
                yaml.dump({'attempts': entries}, fh, allow_unicode=True)
            os.replace(tmp, self._attempts_index_file())
        except Exception as e:
            self.log(i18n.tr("Не удалось записать журнал попыток: {err}", err=e),
                     logging.WARNING)

    # === Точка продолжения прогона (processing_state.yaml) ===
    # Единый механизм над режимами: «коммит» = успешная нарезка попытки
    # (или завершение файла). Файл на диске = прогон можно продолжить
    # в том же режиме; полное завершение удаляет файл.

    _STATE_LOCK = threading.Lock()

    def _processing_state_file(self):
        return os.path.join(self.output_folder, 'processing_state.yaml')

    def _save_processing_state(self, mode, file_index, pos, number=None, percent=None):
        """Атомарно сохраняет точку продолжения: файлы до file_index
        закоммичены полностью, в файле file_index нарезано до pos секунд
        (реальных), последняя сохранённая попытка - number.
        Страховка: в пределах прогона точка только движется вперёд -
        запись позади уже сохранённой (file_index, pos) пропускается."""
        if percent is None:
            percent = getattr(self, '_progress_percent', 0.0) or 0.0
        with self._STATE_LOCK:
            mark = (int(file_index), float(pos))
            prev = getattr(self, '_run_commit', None)
            if prev is not None and prev[0] == mode and mark < prev[1]:
                return
            self._run_commit = (mode, mark)
        try:
            data = {'mode': mode, 'status': 'interrupted',
                    'files': [os.path.basename(f) for f in self.selected_files],
                    'file_index': int(file_index), 'pos': float(pos),
                    'number': int(number) if number else None,
                    'percent': float(percent),
                    'when': datetime.datetime.now().isoformat(timespec='seconds')}
            tmp = self._processing_state_file() + '.tmp'
            with self._STATE_LOCK:
                with open(tmp, 'w', encoding='utf-8') as fh:
                    yaml.dump(data, fh, allow_unicode=True)
                os.replace(tmp, self._processing_state_file())
        except Exception as e:
            self.log(i18n.tr("Не удалось сохранить состояние прогона: {err}", err=e),
                     logging.WARNING)

    def _load_processing_state(self):
        f = self._processing_state_file()
        if os.path.exists(f):
            try:
                with open(f, encoding='utf-8') as fh:
                    return yaml.safe_load(fh) or None
            except Exception:
                pass
        return None

    def _load_resume_state(self):
        """Точка продолжения, применимая прямо сейчас: список файлов -
        префикс текущего выделения, file_index в пределах, и режим прогона
        совпадает с текущими чекбоксами."""
        state = self._load_processing_state()
        if not state or state.get('mode') != self._strategy():
            return None
        if not self._state_matches_files(state):
            return None
        return state

    def _state_matches_files(self, state):
        """Точку продолжения можно применить, если сохранённый список файлов
        - префикс текущего выделения и file_index в его пределах."""
        if not state:
            return False
        saved = state.get('files') or []
        cur = [os.path.basename(f) for f in self.selected_files]
        if not saved or len(saved) > len(cur):
            return False
        if saved != cur[:len(saved)]:
            return False
        return 0 <= int(state.get('file_index', 0)) < len(saved)

    def _clear_processing_state(self):
        with self._STATE_LOCK:
            self._run_commit = None
        try:
            f = self._processing_state_file()
            if os.path.exists(f):
                os.remove(f)
        except Exception:
            pass

    def _clear_attempts_journal(self):
        try:
            f = self._attempts_index_file()
            if os.path.exists(f):
                os.remove(f)
        except Exception:
            pass

    def _run_file_index(self, source_video):
        """Индекс исходника в текущем прогоне (для коммита)."""
        base = os.path.basename(source_video)
        for i, f in enumerate(self.selected_files):
            if os.path.basename(f) == base:
                return i
        return None

    # === Старт/стоп прогона ===

    def start_processing(self, force_restart=False):
        """Запускает обработку видео. force_restart - «Начать заново»:
        точка продолжения и журнал попыток сбрасываются, нарезка с №1."""
        # защита от второго воркера: идёт прогон/скан/нарезка или прошлый
        # поток ещё дорабатывает после «Стоп» (кнопка «Заново» видна и во
        # время прогона, запущенного «Продолжить»)
        if self._run_busy():
            messagebox.showinfo(i18n.tr("Информация"),
                                i18n.tr("Идёт обработка - дождитесь завершения."))
            return

        self._sync_params_from_ui()
        self.commit_pending_zone()
        # на случай, если папка по умолчанию, надо добавить проверку и делать это только если output_folder не exists
        self.save_processing_config()
        self.on_output_folder_changed()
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
        if force_restart:
            self._clear_processing_state()
            self._clear_attempts_journal()
            self._clear_processed_marks()
        # Единая точка продолжения над режимами: state применим только
        # при совпадении режима (см. _load_resume_state)
        self._run_mode = self._strategy()
        # монотонность точки продолжения считается заново для прогона
        self._run_commit = None
        state = self._load_resume_state()
        resumed = bool(state and not force_restart)
        if resumed:
            self._run_last_number = int(state.get('number') or 0)
            percent = float(state.get('percent') or 0.0)
            self._progress_percent = percent
            self.progress_var.set(percent)
            self.log(i18n.tr("Продолжаем прерванный прогон (режим «{mode}»): "
                             "файл {n}/{count}, коммит на {pos:.0f}с, "
                             "попытки с №{num}",
                             mode=self._mode_label(self._run_mode),
                             n=int(state.get('file_index', 0)) + 1,
                             count=len(self.selected_files),
                             pos=float(state.get('pos') or 0.0),
                             num=self._run_last_number + 1))
        else:
            self._run_last_number = 0
        self.processing = True
        # ETA прогона: точка отсчёта + взвешенный прогресс с чистого листа
        self._progress_run_t0 = time.time()
        self._progress_done_fraction = 0.0
        self._progress_weights = None
        # прогнозная длительность всего прогона (для блендинга ETA в начале)
        self._run_est_total = self._predicted_run_sec()
        self._disk_check_t = 0.0
        # предупреждение о месте: пишущим режимам нужно ~размер исходников
        if self._run_mode in ('auto', 'attempts'):
            need = self._strategy_disk_gb()
            free = self._disk_free_gb()
            if free is not None and free < need:
                self.log(i18n.tr("Внимание: на диске свободно {free:.1f} ГБ, "
                                 "для нарезки может потребоваться ~{need:.1f} ГБ. "
                                 "При нехватке места прогон остановится сам - "
                                 "можно будет продолжить после освобождения",
                                 free=free, need=need), logging.WARNING)
        self._active_slowmo_factor = self._ui_slowmo_factor()
        self._lock_run_buttons()
        if not resumed:
            # при «Продолжить» бар стартует с сохранённого процента
            self._progress_percent = 0.0
            self.progress_var.set(0)
        self.log(i18n.tr("Запускаем процессинг файлов с roi={roi}", roi=self.roi))
        # Запускаем обработку в отдельном потоке
        strategy = self._strategy()
        if strategy == 'manual':
            self._start_worker(self.process_scan)
        elif strategy == 'attempts':
            self._start_worker(self.process_attempts)
        elif strategy == 'athletes':
            self._start_worker(self.process_athlete_scan)
        else:
            self._start_worker(self.process_videos)

    def _start_worker(self, target):
        """Запускает поток обработки со страховкой: любая ошибка внутри воркера
        логируется и гарантированно возвращает кнопки в активное состояние."""
        self._progress_file_t0 = None
        self._progress_file_name = ''

        def run():
            try:
                target()
            except Exception:
                self.log(i18n.tr("Ошибка потока обработки: {err}", err=traceback.format_exc()),
                         logging.ERROR)
                self.processing = False
                self.post_ui(lambda: self._after_worker_ui(False))
        self._worker_thread = threading.Thread(target=run, daemon=True)
        self._worker_thread.start()

    def _worker_alive(self):
        """Поток последнего _start_worker ещё работает (после «Стоп» он
        может дорабатывать: дорезать очередь, сохранить итоги)."""
        t = getattr(self, '_worker_thread', None)
        return t is not None and t.is_alive()

    def _run_busy(self):
        """Идёт любая фоновая работа с кнопками обработки."""
        return bool(self.processing or self.scan_running or self.cut_running
                    or self._worker_alive())

    def _lock_run_buttons(self):
        """Старт фоновой задачи: «Обработать» и «⟲ Заново» недоступны до
        _after_worker_ui (реального конца потока), «Стоп» доступен."""
        self.button_process.config(state=tk.DISABLED)
        restart = getattr(self, 'button_restart', None)
        if restart is not None:
            restart.config(state=tk.DISABLED)
        self.button_stop.config(state=tk.NORMAL)
        self._sync_progress_area()

    def stop_processing(self):
        if not self.processing:
            messagebox.showinfo(i18n.tr("Информация"), i18n.tr("Нет активной обработки."))
            return

        self.processing = False
        self.log(i18n.tr("Обработка прервана пользователем."))

        # Кнопки переключат финальные блоки задач после остановки всех потоков
        self.progress_var.set(0)

    def _after_worker_ui(self, still_busy):
        """Обновляет кнопки после завершения задачи; если работают другие - не трогаем."""
        if not still_busy:
            self.button_process.config(state=tk.NORMAL)
            restart = getattr(self, 'button_restart', None)
            if restart is not None:
                restart.config(state=tk.NORMAL)
            self.button_stop.config(state=tk.DISABLED)
            self._progress_file_t0 = None
            if hasattr(self, 'progress_info_var'):
                self.progress_info_var.set('')
            self.update_process_button_state()
            self._apply_sources_state()
        self.update_cut_button_state()
        self._sync_progress_area()

    # === Воркеры режимов ===

    def process_videos(self):
        """Обрабатывает видео в отдельном потоке (авто-режим: нарезать всё).
        Детекция - стриминговый скан по ключевым кадрам; нарезка каждой
        попытки - в фоновом потоке через очередь, детекция не ждёт диск.
        Прерванный прогон (сон, обрыв, кнопка Стоп) продолжается по
        processing_state.yaml: fresh-запуск всегда с попытки №1 с перезаписью,
        «Продолжить» - с последней нарезанной попытки."""
        t0 = time.time()
        try:
            from splitter import process_video
            files = list(self.selected_files)

            state = self._load_resume_state()
            if state:
                start_file_index = int(state.get('file_index', 0))
                resume_pos = float(state.get('pos', 0.0))
                begin_number = self._run_last_number + 1
            else:
                start_file_index = 0
                resume_pos = 0.0
                begin_number = 1
                self._clear_processing_state()

            # Очередь нарезки: детектор только кладёт попытки, отдельный
            # поток нарезает (remux ~1-3с на попытку) и коммитит точку
            # продолжения (см. _cut_attempt_now)
            cut_q = queue.Queue()
            # дедуп перекрывающихся зон (как в ручном скане). При резюме
            # список заполняется из журнала: с отдельными попытками на
            # каждого атлета точка продолжения может стоять в начале ещё
            # идущей попытки другого атлета, и уже нарезанные попытки после
            # неё найдутся повторно
            split = bool(self.processing_params.get('split_athletes', 1.0))
            self._cut_dedup_seen = []
            if state:
                self._cut_dedup_seen = [
                    (e.get('source'), float(e.get('start', 0)), float(e.get('end', 0)))
                    for e in self._load_attempts_index() if e.get('source')]
            self._cut_dedup_lock = threading.Lock()

            def progress_hook(fi, fc, si, sc):
                if fi != cur_file['idx']:
                    cur_file['idx'] = fi
                    # файл закоммичен целиком
                    self._save_processing_state('auto', fi, 0.0,
                                                self._run_last_number or None)
                self.on_processing_progress(fi, fc, si, sc)

            cur_file = {'idx': start_file_index}

            def _cutter():
                while True:
                    attempt = cut_q.get()
                    if attempt is None:
                        break
                    try:
                        self._cut_attempt_now(attempt)
                    except Exception as e:
                        self.log(i18n.tr("Ошибка нарезки попытки {n}: {err}",
                                         n=attempt.number, err=e), logging.ERROR)
                    cut_q.task_done()

            cutter = threading.Thread(target=_cutter, daemon=True)
            cutter.start()

            def on_attempt(attempt):
                # тот же дедуп, что в ручном скане: зона, пересекающаяся
                # с уже нарезанной, - дубль области (паддинги смыкаются)
                with self._cut_dedup_lock:
                    for (f, s, e) in self._cut_dedup_seen:
                        if f == os.path.basename(attempt.source_video) and \
                                zones_duplicate(s, e, attempt.start, attempt.end,
                                                split):
                            self.log(i18n.tr("Зона ({src} ~{start:.0f}с) пересекается "
                                             "с уже нарезанной - пропускаю",
                                             src=os.path.basename(attempt.source_video),
                                             start=attempt.start))
                            return True
                    self._cut_dedup_seen.append(
                        (os.path.basename(attempt.source_video),
                         attempt.start, attempt.end))
                cut_q.put(attempt)
                return True  # остановка - через should_continue

            try:
                learned_out = {}
                process_video(files, self.roi, on_attempt, begin_number,
                              params=self.processing_params,
                              progress_callback=progress_hook,
                              should_continue=lambda: self.processing,
                              slowmo_factor=self._active_slowmo_factor,
                              scan_mode=True,
                              log_fn=self.log,
                              start_file_index=start_file_index,
                              resume_pos=resume_pos,
                              learned=self._learned_seed(),
                              learned_out=learned_out,
                              entry_zone=getattr(self, 'entry_zone', None))
                self._store_learned(learned_out)
            finally:
                cut_q.put(None)
                cutter.join(timeout=600)
            self.log(i18n.tr("Файлы {files} успешно обработаны.", files=files))
            if self.processing:
                for f in files:
                    if os.path.exists(f):
                        self._mark_processed(f, 'auto')
                self._clear_processing_state()
                self.log(i18n.tr("Прогон завершён полностью - точка продолжения сброшена"))
            self._log_processing_summary(i18n.tr("Нарезка всех попыток (авто)"),
                                         self.selected_files, t0, self.processing)
        except Exception as e:
            error_trace = traceback.format_exc()
            self.log(i18n.tr("Ошибка обработки: {err} {trace}", err=e, trace=error_trace))
        finally:
            self.scan_running = False
            self.processing = self.cut_running
            self.root.after(0, lambda: self._after_worker_ui(self.processing))

    def process_scan(self):
        """Сканирует файлы и собирает кандидатов попыток (ручной режим).
        Кандидаты неточные (шаг SCAN_INTERVAL), нарезаются после подтверждения.
        Повторный скан ДОБАВЛЯЕТ новых кандидатов, не трогая существующие
        (уже отмеченные/нарезанные не пропадают) - удобно, если с первыми
        параметрами что-то не нашлось. Может идти одновременно с нарезкой
        кандидатов (кнопка «Нарезать»)."""
        self.scan_running = True
        t0 = time.time()
        try:
            from splitter import process_video
            existing = list(self.candidates)
            if existing:
                self.log(i18n.tr("Пересканирование: {n} существующих разметок сохраняются, "
                                 "новые добавляются без дублей", n=len(existing)))
            learned_out = {}
            process_video(self.selected_files, self.roi, self.on_candidate_found,
                          1, params=self.processing_params,
                          progress_callback=self.on_processing_progress,
                          should_continue=lambda: self.processing,
                          slowmo_factor=self._active_slowmo_factor,
                          scan_mode=True,
                          log_fn=self.log,
                          learned=self._learned_seed(),
                          learned_out=learned_out,
                          entry_zone=getattr(self, 'entry_zone', None))
            self._store_learned(learned_out)
            self.save_candidates()
            if self.processing:
                for f in self._available_sources():
                    self._mark_processed(f, 'manual')
            self._log_processing_summary(i18n.tr("Скан разметок (ручной)"),
                                         self.selected_files, t0, self.processing)
            pending = [c for c in self.candidates if c['status'] == 'pending']
            self.log(i18n.tr("Сканирование завершено: всего разметок {n}. "
                             "Снимите галочки с ненужных и нажмите «Нарезать».", n=len(pending)))
        except Exception as e:
            self.log(i18n.tr("Ошибка сканирования: {err} {trace}", err=e,
                             trace=traceback.format_exc()), logging.ERROR)
        finally:
            self.scan_running = False
            self.processing = self.cut_running
            still_busy = self.processing
            self.post_ui(lambda: self._after_worker_ui(still_busy))
            self.post_ui(self.update_attempt_thumbnails)

    def process_attempts(self):
        """Стратегия 'Попытки (атриб.)': сплиттер попыток (YOLO-seg + трекинг),
        нарезка попыток и автоатрибуция по банкам подтверждённых атлетов."""
        t0 = time.time()
        try:
            import splitter  # лениво: torch+ultralytics
            # ROI как в сканировании: полигон/прям без преобразований -
            # иначе детекция уходит (bbox-кроп меняет масштаб атлета для YOLO)
            roi = self.roi
            store = self._load_profile_store()
            # Удаляем записи, для которых нет .mp4 файлов (старые попытки из прошлых запусков)
            stale = [n for n in store if not os.path.exists(os.path.join(self.output_folder, n))]
            if stale:
                self.log(i18n.tr("Удаляю {n} устаревших записей из store: {names}",
                                 n=len(stale), names=', '.join(stale)))
                for n in stale:
                    del store[n]
            # мёртвые привязки маппинга - до построения банков и нумерации,
            # иначе новая попытка с тем же номером унаследует чужую привязку
            self._prune_athlete_mapping()
            # атрибуция атлетов на текущем этапе отключена: режим только
            # нарезает попытки (единый кейфрейм-детектор, без OSNet/банков)
            # Единая точка продолжения: резюме по закоммиченной зоне
            resume = self._load_resume_state()
            resume_file_index = int(resume.get('file_index', 0)) if resume else 0
            resume_pos = float(resume.get('pos') or 0.0) if resume else 0.0
            number = self._run_last_number + 1 if resume else self._next_attempt_number()
            start_pad = float(self.processing_params.get('attempt_start_padding', 2))
            # запас на вход атлета в ROI, как в точном анализе старого пайплайна
            margin = float(self.processing_params.get('scan_interval', 2.5)) + 1.0
            end_pad = float(self.processing_params.get('attempt_end_padding', 0.5))
            found_in_file = [0]

            # Очередь нарезки: скан-поток только отдаёт границы попыток,
            # отдельный поток снимает превью и режет (remux) - детекция
            # не ждёт диск (как в авто-режиме, см. process_videos)
            cut_q = queue.Queue()
            self._cut_dedup_seen = []
            self._cut_dedup_lock = threading.Lock()

            # конец файла коммитит сам нарезчик (метка _FileDone в очереди
            # после последней попытки файла) - точка продолжения не уходит
            # вперёд ненарезанных попыток и не откатывается назад
            cutter = threading.Thread(target=self._cut_queue_worker,
                                      args=(cut_q, 'attempts'), daemon=True)
            cutter.start()

            def on_attempt_found(r):
                nonlocal number
                # резюме: попытка целиком в закоммиченной зоне - не режем повторно
                if resume and self._run_file_index(r['source']) == resume_file_index \
                        and float(r['end']) <= resume_pos:
                    self.log(i18n.tr("Попытка ({src} ~{start:.0f}с) уже нарезана (закоммичена) - пропускаю",
                                     src=os.path.basename(r['source']), start=r['start']))
                    return True
                # дедуп перекрывающихся зон (как в авто-режиме)
                with self._cut_dedup_lock:
                    for (f, s, e) in self._cut_dedup_seen:
                        if f == r['source'] and max(s, r['start']) < min(e, r['end']):
                            self.log(i18n.tr("Зона ({src} ~{start:.0f}с) пересекается "
                                             "с уже нарезанной - пропускаю",
                                             src=os.path.basename(r['source']),
                                             start=r['start']))
                            return True
                    self._cut_dedup_seen.append(
                        (r['source'], r['start'], r['end']))
                # границы от детектора сырые; паддинг применяем здесь один раз
                preroll = max(0.0, r['start'] - start_pad)
                from splitter import AttemptInfo
                info = AttemptInfo(r['source'], preroll,
                                   r['end'] + end_pad, number,
                                   None, None, None, None,
                                   thumb_t=r.get('thumb_t') or r['start'])
                cut_q.put(info)
                self.log(i18n.tr("  Попытка {attempt}: {start:.1f}-{end:.1f}с "
                                 "(лодка {boat}°)",
                                 attempt=f"{number:04d}.mp4", start=r['start'],
                                 end=r['end'],
                                 boat=r['boat_top'] * 10 if r['boat_top'] is not None else '-'))
                number += 1
                found_in_file[0] += 1
                return True

            for file_index, video_path in enumerate(self.selected_files):
                if not self.processing:
                    break
                base = os.path.splitext(os.path.basename(video_path))[0]
                if file_index < resume_file_index:
                    # резюме: файлы до точки продолжения закоммичены полностью
                    self.log(i18n.tr("[{i}/{n}] {file}: уже обработан - пропускаю",
                                     i=file_index + 1, n=len(self.selected_files),
                                     file=os.path.basename(video_path)))
                    continue
                if self._skip_missing_source(video_path, file_index):
                    continue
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
                try:
                    results = splitter.process_video_athletes(
                        video_path, roi,
                        should_continue=lambda: self.processing,
                        log_cb=self.log,
                        params=self.processing_params,
                        reid_embed_rate=float(self.processing_params.get('reid_embed_rate', 5)),
                        slowmo_factor=self._active_slowmo_factor,
                        athlete_attribution=False,
                        attempt_found_cb=lambda r, src=video_path: on_attempt_found({**r, 'source': src}),
                        progress_cb=lambda pos, tot, fi_=file_index, nf=len(self.selected_files):
                            self.on_processing_progress(fi_, nf, pos, tot))
                except Exception as e:
                    self.log(i18n.tr("Ошибка обработки {file}: {err}", file=base, err=e), logging.ERROR)
                    continue
                self._log_file_done(base, f_size, f_t0)
                if self.processing:
                    # скан файла дошёл до конца: файл закоммитит нарезчик,
                    # когда дорежет его попытки из очереди
                    cut_q.put(_FileDone(file_index, video_path))

                if not results and self.processing:
                    self.log(i18n.tr("  Попыток не найдено. Если попытки в файле точно есть - "
                                     "проверьте ROI (атлет должен быть целиком внутри области) "
                                     "и пороги (мин. длительность попытки)"),
                             logging.WARNING)

                self._save_profile_store(store)

            # дожидаемся нарезки хвоста очереди перед завершением прогона:
            # без таймаута - каждая нарезка ограничена таймаутами ffmpeg,
            # а после «Стоп» нарезчик пропускает остаток очереди
            cut_q.put(None)
            cutter.join()

            if self.processing:
                self._clear_processing_state()
                self.log(i18n.tr("Прогон завершён полностью - точка продолжения сброшена"))
            self._log_processing_summary(i18n.tr("Сохранение попыток"),
                                         self.selected_files, t0, self.processing)
        except Exception as e:
            self.log(i18n.tr("Ошибка режима попыток: {err} {trace}", err=e,
                             trace=traceback.format_exc()), logging.ERROR)
        finally:
            # страховка: нарежчик не должен остаться в вечном ожидании очереди
            if 'cut_q' in locals():
                try:
                    cut_q.put_nowait(None)
                except Exception:
                    pass
            self.processing = False
            self.post_ui(lambda: self._after_worker_ui(False))
            self.post_ui(self.update_attempt_thumbnails)
            self.post_ui(self.update_athlete_list)

    def process_athlete_scan(self):
        """Стратегия 'Скан атлетов': тот же keyframe-сплиттер, но БЕЗ нарезки
        клипов - сегменты присутствия атлетов с мгновенной атрибуцией по
        банкам (локальный маппинг + глобальный реестр). Результаты - в
        segments.yaml + segment_profiles.npz, показываются на вкладке 'Скан'.
        Подтверждение сегмента пополняет реестр."""
        t0 = time.time()
        try:
            import splitter  # лениво: torch+ultralytics
            # ROI как в сканировании (полигон/прям без преобразований)
            roi = self.roi
            self._prune_athlete_mapping()
            banks = self._athlete_banks(self._load_profile_store())
            if banks:
                self.log(i18n.tr("Банки атлетов: {names}", names=', '.join(banks.keys())))
            else:
                self.log(i18n.tr("Банков нет - сегменты будут 'не разобрано'; "
                                 "подтвердите атлета на строке сегмента - банк пополнится"))
            segs = list(self.athlete_segments)
            profiles = self._segment_profiles
            state = {'counter': 0, 'file': None,
                     'num': max([s.get('num', 0) for s in segs] or [0]) + 1}

            def on_segment_found(r):
                src = r['source']
                base = os.path.basename(src)
                if state['file'] != base:
                    # повторный скан файла заменяет его старые сегменты
                    state['file'] = base
                    state['counter'] = 0
                    segs[:] = [s for s in segs if s['file'] != base]
                    for k in [k for k in profiles if k.startswith(base + '#')]:
                        del profiles[k]
                key = f"{base}#{state['counter']}"
                state['counter'] += 1
                seg = {'key': key, 'file': base, 'source': src,
                       'num': state['num'],
                       'start': round(float(r['start']), 2),
                       'end': round(float(r['end']), 2),
                       'thumb_t': round(float(r.get('thumb_t') or r['start']), 2),
                       'athlete': None, 'sim': None, 'confirmed': False}
                state['num'] += 1
                srt = []
                if r['reid'] is not None:
                    vest_full = np.concatenate([r['vest'], r['reid']]) \
                        if r['vest'] is not None else r['reid']
                    n = np.linalg.norm(vest_full)
                    prof = {'vest': vest_full / max(n, 1e-9),
                            'boat': r['boat'] if r['boat'] is not None else np.zeros(18)}
                    if r.get('profile_version'):
                        prof['version'] = r['profile_version']
                    profiles[key] = prof
                    sims = {a: self._attempt_athlete_sim(prof, b)[0]
                            for a, b in banks.items()}
                    srt = sorted(sims.items(), key=lambda kv: -kv[1])
                    if srt:
                        best, s = srt[0]
                        second = srt[1][1] if len(srt) > 1 else 0.0
                        seg['sim'] = round(float(s), 3)
                        if s >= self.attribution.ATTEMPT_SIM_THRESHOLD and \
                                s - second >= self.attribution.ATTEMPT_SIM_MARGIN:
                            seg['athlete'] = best
                segs.append(seg)
                if seg['athlete']:
                    who = f"{seg['athlete']} {seg['sim'] * 100:.0f}%"
                elif srt:
                    who = f"{srt[0][0]} {seg['sim'] * 100:.0f}%?"
                else:
                    who = i18n.tr("не разобрано")
                self.log(i18n.tr("  Сегмент №{num}: {who} — {start:.1f}–{end:.1f}с "
                                 "({file})", num=seg['num'], who=who,
                                 start=seg['start'], end=seg['end'], file=base))
                # живое обновление панели: сегменты появляются по мере скана
                self.athlete_segments = list(segs)
                self.need_update_segments = True
                self.need_update_attempts = True  # плитки в основной сетке

            # Единая точка продолжения: резюме по закоммиченным файлам
            resume = self._load_resume_state()
            resume_file_index = int(resume.get('file_index', 0)) if resume else 0

            for file_index, video_path in enumerate(self.selected_files):
                if not self.processing:
                    break
                if file_index < resume_file_index:
                    # резюме: файлы до точки продолжения закоммичены полностью
                    self.log(i18n.tr("[{i}/{n}] {file}: уже обработан - пропускаю",
                                     i=file_index + 1, n=len(self.selected_files),
                                     file=os.path.basename(video_path)))
                    continue
                if self._skip_missing_source(video_path, file_index):
                    continue
                base = os.path.splitext(os.path.basename(video_path))[0]
                self.log(i18n.tr("[{i}/{n}] "
                                 "Скан атлетов: {file} ...", i=file_index + 1,
                                 n=len(self.selected_files),
                                 file=os.path.basename(video_path)))
                self._log_source_diagnostics(video_path)
                f_t0 = time.time()
                f_size = 0
                try:
                    f_size = os.path.getsize(video_path)
                except OSError:
                    pass
                tmp_dir = os.path.join(self.output_folder, f".scan_tmp_{base}")
                try:
                    splitter.process_video_athletes(
                        video_path, roi,
                        should_continue=lambda: self.processing,
                        log_cb=self.log,
                        params=self.processing_params,
                        reid_embed_rate=float(self.processing_params.get('reid_embed_rate', 5)),
                        slowmo_factor=self._active_slowmo_factor,
                        attempt_found_cb=lambda r, src=video_path: on_segment_found({**r, 'source': src}),
                        progress_cb=lambda pos, tot, fi_=file_index, nf=len(self.selected_files):
                            self.on_processing_progress(fi_, nf, pos, tot))
                except Exception as e:
                    self.log(i18n.tr("Ошибка обработки {file}: {err}", file=base, err=e), logging.ERROR)
                    continue
                finally:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                self._log_file_done(base, f_size, f_t0)
                if self.processing:
                    self._mark_processed(video_path, 'athletes')
                    # файл закоммичен целиком
                    self._save_processing_state('athletes', file_index + 1, 0.0,
                                                self._run_last_number or None)

            self.athlete_segments = segs
            self._save_segments()
            self._save_segment_profiles()
            self.log(i18n.tr("Скан атлетов завершён: {n} сегментов. "
                             "Подтверждайте атлетов на вкладке 'Скан'", n=len(segs)))
            if self.processing:
                self._clear_processing_state()
                self.log(i18n.tr("Прогон завершён полностью - точка продолжения сброшена"))
            self._log_processing_summary(i18n.tr("Скан атлетов"),
                                         self.selected_files, t0, self.processing)
        except Exception as e:
            self.log(i18n.tr("Ошибка скана атлетов: {err} {trace}", err=e,
                             trace=traceback.format_exc()), logging.ERROR)
        finally:
            self.processing = False
            self.need_update_segments = True
            self.root.after(0, lambda: self._after_worker_ui(False))
            self.root.after(0, self._raise_scan_tab)

    # === Нарезка попыток (ffmpeg remux + превью + журнал) ===

    def _cut_queue_worker(self, cut_q, mode):
        """Поток нарезки режима «Сохранение попыток»: режет попытки из
        очереди по порядку и коммитит конец файла по метке _FileDone -
        строго после его последней попытки. None - конец очереди.
        После «Стоп» (или нехватки места) остаток очереди пропускается,
        а файлы с пропущенными попытками не коммитятся: «Продолжить»
        дорежет их с последней нарезанной попытки."""
        unfinished = set()  # индексы файлов с прерванной нарезкой
        while True:
            item = cut_q.get()
            try:
                if item is None:
                    break
                if isinstance(item, _FileDone):
                    if item.file_index not in unfinished:
                        self._mark_processed(item.video_path, mode)
                        # файл закоммичен целиком
                        self._save_processing_state(
                            mode, item.file_index + 1, 0.0,
                            self._run_last_number or None)
                    continue
                if not self.processing:
                    unfinished.add(self._run_file_index(item.source_video))
                    continue
                try:
                    # превью снимает _cut_attempt_now: кадр исходника
                    # на thumb_t в родном разрешении (save_still)
                    self._cut_attempt_now(item)
                except Exception as e:
                    self.log(i18n.tr("Ошибка нарезки попытки {n}: {err}",
                                     n=item.number, err=e), logging.ERROR)
                if not self.processing:
                    # нарезка остановлена внутри (место на диске кончилось)
                    unfinished.add(self._run_file_index(item.source_video))
            finally:
                cut_q.task_done()

    def _next_attempt_number(self):
        """Следующий свободный номер попытки в папке дня. Регистронезависимо
        (.MP4 тоже): если исходник лежит в рабочей папке и называется NNNN.mp4,
        его номер резервируется - иначе нарезка перезапишет исходник."""
        nums = []
        if os.path.exists(self.output_folder):
            for f in os.listdir(self.output_folder):
                if f.lower().endswith('.mp4') and f[:4].isdigit():
                    nums.append(int(f[:4]))
        return max(nums, default=0) + 1

    def _video_has_audio(self, video_path):
        """Проверяет наличие аудио-дорожки (с кэшем по файлу)"""
        if video_path not in self._audio_stream_cache:
            self._audio_stream_cache[video_path] = has_audio_stream(video_path)
        return self._audio_stream_cache[video_path]

    def _get_file_duration(self, video_path):
        """Длительность видеофайла в секундах (с кэшем по файлу).
        Файла нет на диске - 0 без вызова ffprobe и без кэша (флешку
        могут подключить позже)."""
        if not video_path or not os.path.isfile(video_path):
            return 0.0
        if video_path not in self._file_duration_cache:
            try:
                d = float(subprocess.check_output(
                    [get_ffprobe_path(), '-v', 'error', '-show_entries', 'format=duration',
                     '-of', 'csv=p=0', video_path], timeout=30).decode().strip())
            except Exception:
                d = 0.0
            self._file_duration_cache[video_path] = d
        return self._file_duration_cache[video_path]

    def _estimate_output_bytes(self, video_path, duration_real):
        """Оценка размера нарезанного видео по битрейту исходника.
        Без слоумо - потоковое копирование: размер = битрейт * длительность.
        Слоумо - перекодирование x264 crf18: по замеру на реальном 4K-исходнике
        выход получается ~в 3 раза меньше битрейта камеры (эмпирический /3)."""
        if not video_path or not os.path.isfile(video_path):
            return 0
        slowmo = self._ui_slowmo_factor()
        try:
            size = os.path.getsize(video_path)
        except OSError:
            return 0
        fdur = self._get_file_duration(video_path)
        if size <= 0 or fdur <= 0 or duration_real <= 0:
            return 0
        return size / fdur * duration_real * slowmo / (3.0 if slowmo > 1 else 1.0)

    @staticmethod
    def _fmt_size(nbytes):
        """Человекочитаемый размер: КБ/МБ/ГБ"""
        if nbytes >= 1024 ** 3:
            return i18n.tr("{n:.1f} ГБ", n=nbytes / 1024 ** 3)
        if nbytes >= 1024 ** 2:
            return i18n.tr("{n:.0f} МБ", n=nbytes / 1024 ** 2)
        return i18n.tr("{n:.0f} КБ", n=nbytes / 1024)

    def _remux_clip(self, source_video, start_real, duration_real, output_file,
                    slowmo, label):
        """Вырезка интервала из исходника в output_file (ffmpeg stream copy;
        для слоумо - сжатие таймстампов -itsscale, см. ниже).
        Возвращает True при успехе."""
        ffmpeg = get_ffmpeg_path()
        if not ffmpeg:
            self.log(i18n.tr("ffmpeg не найден: ни в PATH, ни в папке bin рядом с программой"),
                     logging.ERROR)
            return False
        if slowmo > 1:
            # Слоумо: кадры в контейнере идут с интервалом 1/24с, а поток H.264
            # содержит 96 уникальных кадров в секунду. Сжимаем таймстампы в
            # slowmo раз (-itsscale) и выставляем timescale = 96000, чтобы
            # плеер воспроизводил попытку на реальной скорости (96 к/с)
            # без перекодирования. -ss/-t задаются в реальных секундах.
            ts = int(slowmo * 24) * 1000  # 96000 для 96 fps
            self.log(i18n.tr("Слоумо 1/{slowmo}: remux {start:.2f}s.."
                             "{end:.2f}s (реальных), stream copy "
                             "(itsscale={itsscale}, timescale={ts})",
                             slowmo=slowmo, start=start_real,
                             end=start_real + duration_real,
                             itsscale=1 / slowmo, ts=ts))
            cmd = [ffmpeg,
                   "-itsscale", f"{1 / slowmo}",
                   "-i", source_video,
                   "-ss", f"{start_real:.3f}",
                   "-t", f"{duration_real:.3f}",
                   "-c", "copy",
                   "-video_track_timescale", str(ts),
                   "-map", "0:v:0",
                   "-movflags", "+faststart",
                   "-y", output_file]
            if self._video_has_audio(source_video):
                cmd += ["-map", "0:a:0?"]
        else:
            cmd = [ffmpeg, "-ss", str(start_real), "-i", source_video,
                   "-t", str(duration_real), "-c", "copy", "-y", output_file]
        try:
            kwargs = {'capture_output': True, 'text': True, 'errors': 'replace',
                      'timeout': 300}
            if hasattr(subprocess, 'CREATE_NO_WINDOW'):
                kwargs['creationflags'] = subprocess.CREATE_NO_WINDOW
            result = subprocess.run(cmd, **kwargs)
            if result.returncode != 0:
                self.log(i18n.tr("Ошибка ffmpeg для {label}: {err}", label=label,
                                 err=result.stderr[-500:]), logging.ERROR)
                return False
        except subprocess.TimeoutExpired:
            self.log(i18n.tr("Таймаут ffmpeg для {label} (>300с)", label=label), logging.ERROR)
            return False
        except Exception as e:
            self.log(i18n.tr("Ошибка запуска ffmpeg для {label}: {err}", label=label, err=e), logging.ERROR)
            return False

        # Контрольная проверка: длительность выхода должна совпадать с ожидаемой.
        # Расхождение означает, что вырезка попала не туда (например, неверный
        # режим слоумо или кривые таймстампы исходника).
        try:
            out_duration = float(subprocess.check_output(
                [get_ffprobe_path(), '-v', 'error', '-show_entries', 'format=duration',
                 '-of', 'default=noprint_wrappers=1:nokey=1', output_file],
                timeout=60).decode().strip())
            if abs(out_duration - duration_real) > max(1.0, duration_real * 0.2):
                self.log(i18n.tr("ВНИМАНИЕ: {label}: длительность результата "
                                 "{out:.2f}s сильно отличается от ожидаемой "
                                 "{expect:.2f}s - проверьте режим слоумо",
                                 label=label, out=out_duration, expect=duration_real),
                         logging.WARNING)
        except Exception:
            pass
        return True

    def _cut_attempt_now(self, attempt):
        """Нарезает одну попытку (jpg + mp4 + запись в журнал).
        Вызывается из фонового потока нарезки (очередь), детекция не ждёт диск.
        Возвращает True при успехе (тогда точка продолжения сдвигается)."""
        output_file = os.path.join(self.output_folder, f"{attempt.number:04d}.mp4")
        duration = attempt.end - attempt.start
        if duration <= 0:
            self.log(i18n.tr("Пропускаем попытку {attempt}: start={start:.2f}s >= end={end:.2f}s",
                             attempt=attempt.number, start=attempt.start, end=attempt.end))
            return False
        free = self._disk_free_gb()
        if free is not None and free < 0.5:
            self.log(i18n.tr("Попытка {attempt}: на диске меньше 0.5 ГБ - нарезка прервана, "
                             "освободите место и нажмите «Продолжить»",
                             attempt=attempt.number), logging.ERROR)
            self.processing = False
            return False
        if self._is_source_video(output_file):
            # страховка: не пишем поверх исходника (кейс-независимо)
            self.log(i18n.tr("Попытка {attempt}: имя совпадает с исходником {file} - "
                             "беру следующий свободный номер",
                             attempt=attempt.number, file=os.path.basename(output_file)),
                     logging.WARNING)
            attempt.number = self._next_attempt_number()
            output_file = os.path.join(self.output_folder, f"{attempt.number:04d}.mp4")
        slowmo = self._active_slowmo_factor
        _t_cut = time.time()
        if not self._remux_clip(attempt.source_video, attempt.start, duration,
                                output_file, slowmo,
                                i18n.tr("попытка {attempt:04d}", attempt=attempt.number)):
            return False
        self.log(i18n.tr("  [perf] нарезка {n:04d} ({d:.0f}с): {dt:.1f}с",
                         n=attempt.number, d=duration, dt=time.time() - _t_cut))
        # превью - после нарезки: номер попытки к этому моменту окончательный
        # (мог смениться выше), а при сбое есть клип для догенерации
        thumb_file = os.path.join(self.output_folder, f"{attempt.number:04d}.jpg")
        if not self._save_attempt_still(attempt.source_video, thumb_file,
                                        self._still_time(attempt), slowmo):
            self.log(i18n.tr("Не удалось снять превью {file} из исходника - "
                             "беру кадр из клипа",
                             file=os.path.basename(thumb_file)), logging.WARNING)
            self.generate_thumbnail(output_file, thumb_file)
        self._record_attempt(attempt)

        self.need_update_attempts = True
        self.log(i18n.tr("Видео попытки готово: {file}", file=output_file))
        # Единый коммит точки продолжения: попытка полностью нарезана ->
        # двигаем processing_state.yaml (для auto и attempts)
        if self._run_mode in ('auto', 'attempts'):
            fi = self._run_file_index(attempt.source_video)
            if fi is not None:
                # resume_pos: попытка другого атлета ещё идёт - продолжать
                # с её начала, а не с конца этой (см. splitter._MultiDetector)
                pos = getattr(attempt, 'resume_pos', None)
                pos = float(attempt.end) if pos is None else float(pos)
                self._save_processing_state(self._run_mode, fi, pos,
                                            int(attempt.number))
            self._run_last_number = int(attempt.number)
        return True

    # === Прогресс, ETA, место на диске ===

    def _ensure_progress_weights(self):
        """Веса файлов по длительности: большие файлы - большая доля бара.
        Ленивая инициализация из рабочего потока; при сбое - равные веса."""
        if getattr(self, '_progress_weights', None) is not None:
            return
        try:
            w = [max(self._get_file_duration(f), 1.0)
                 for f in self.selected_files]
        except Exception:
            w = [1.0] * len(self.selected_files)
        if not w or sum(w) <= 0:
            w = [1.0] * max(1, len(self.selected_files))
        self._progress_weights = w

    def _disk_free_gb(self):
        """Свободное место на диске рабочей папки (ГБ) или None."""
        try:
            return shutil.disk_usage(self.output_folder).free / 1e9
        except Exception:
            return None

    def _check_disk_space_running(self):
        """Периодическая проверка в пишущих режимах: место кончилось -
        корректная остановка (точка продолжения коммитится по попыткам)."""
        if self._run_mode not in ('auto', 'attempts'):
            return
        free = self._disk_free_gb()
        if free is not None and free < 0.5:
            self.log(i18n.tr("Место на диске закончилось ({free:.1f} ГБ) - "
                             "обработка остановлена. Точка продолжения сохранена - "
                             "освободите место и нажмите «Продолжить»",
                             free=free), logging.ERROR)
            self.processing = False

    def on_processing_progress(self, file_index, file_count, frame_index, total_frames):
        """Прогресс обработки. Вызывается из рабочего потока, поэтому только считаем
        процент - сам прогрессбар обновляет periodic_update в главном потоке.
        Доля считается взвешенно по длительности файлов, ETA - и для файла, и
        для всего прогона."""
        if file_count <= 0:
            return
        now = time.time()
        if now - getattr(self, '_disk_check_t', 0.0) >= 10.0:
            self._disk_check_t = now
            self._check_disk_space_running()
        now = time.time()
        # новый файл (или новый запуск) - сбрасываем точку отсчёта ETA
        if getattr(self, '_progress_file_index', None) != file_index or frame_index <= 1:
            self._progress_file_index = file_index
            self._progress_file_t0 = now
            self._progress_file_fp0 = None
            self._progress_file_pos = f"{file_index + 1}/{file_count}"
            if 0 <= file_index < len(self.selected_files):
                self._progress_file_name = os.path.basename(self.selected_files[file_index])
            else:
                self._progress_file_name = ''
            if file_index <= 0:
                # старт прогона (или возврат к первому файлу после резюме)
                self._progress_run_t0 = now
                self._progress_run_fd0 = None
        self._ensure_progress_weights()
        file_progress = min(frame_index / total_frames, 1.0) if total_frames > 0 else 0.0
        if getattr(self, '_progress_file_fp0', None) is None:
            # при резюме прогресс файла может начинаться не с нуля
            self._progress_file_fp0 = file_progress
        w = self._progress_weights
        fi = min(max(file_index, 0), len(w) - 1)
        done = sum(w[:fi]) + w[fi] * file_progress
        if getattr(self, '_progress_run_fd0', None) is None:
            # при резюме доля прогона стартует с уже сделанной части
            self._progress_run_fd0 = done
        self._progress_done_fraction = done / sum(w)
        self._progress_percent = 100.0 * self._progress_done_fraction
        self._progress_file_percent = 100.0 * file_progress

    @staticmethod
    def _fmt_eta(seconds):
        """Человекочитаемая оценка остатка времени"""
        seconds = max(0, int(seconds))
        if seconds >= 60:
            return i18n.tr("~{m} мин {s} с", m=seconds // 60, s=seconds % 60)
        return i18n.tr("~{s} с", s=seconds)

    def _predicted_run_sec(self):
        """Прогнозная длительность прогона (сек) по оценке режима."""
        try:
            files = [f for f in self.selected_files if isinstance(f, str)]
            video_min = sum(max(self._get_file_duration(f), 0.0) for f in files) / 60.0
            if video_min <= 0:
                return 0.0
            factor, _src = self._mode_speed_factor(self._strategy())
            return factor * video_min
        except Exception:
            return 0.0

    def _update_progress_info(self):
        """Строка под прогресс-баром: имя файла + ETA файла и всего прогона"""
        if not self.processing:
            self.progress_info_var.set('')
            return
        parts = []
        name = getattr(self, '_progress_file_name', '')
        pos = getattr(self, '_progress_file_pos', '')
        if name:
            parts.append(f"{name} [{pos}]" if pos else name)
        t0 = getattr(self, '_progress_file_t0', None)
        fp = getattr(self, '_progress_file_percent', 0.0) / 100.0
        fp0 = getattr(self, '_progress_file_fp0', None) or 0.0
        if t0 and fp - fp0 > 0.005:
            # ETA от прироста прогресса в этой сессии (при резюме файл
            # может начинаться не с нуля)
            parts.append(i18n.tr("файлу осталось {eta}", eta=self._fmt_eta(
                (time.time() - t0) * (1.0 - fp) / (fp - fp0))))
        rt0 = getattr(self, '_progress_run_t0', None)
        fd = getattr(self, '_progress_done_fraction', 0.0)
        fd0 = getattr(self, '_progress_run_fd0', None) or 0.0
        if rt0 and fd - fd0 > 0.005:
            elapsed = time.time() - rt0
            eta_obs = elapsed * (1.0 - fd) / (fd - fd0)
            # в начале сессии наблюдаемая ETA шумная - блендим с прогнозом;
            # после 25% прироста верим только наблюдениям
            w = min(1.0, (fd - fd0) / 0.25)
            eta_pred = getattr(self, '_run_est_total', 0.0) * (1.0 - fd)
            eta = w * eta_obs + (1.0 - w) * eta_pred if eta_pred > 0 else eta_obs
            parts.append(i18n.tr("всего осталось {eta}", eta=self._fmt_eta(eta)))
        self.progress_info_var.set(' · '.join(parts))
