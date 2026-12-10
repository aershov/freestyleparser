"""Превью и стоп-кадры попыток, открытие попытки во внешнем плеере.

Стоп-кадр попытки из исходника (_still_time, _save_attempt_still - единая
точка для превью нарезки и скана), превью из нарезанного клипа
(generate_thumbnail), «умное» превью по YOLO (smart_thumbnail) и кнопка
«Обновить превью» (start_thumbnail_regeneration/regenerate_all_thumbnails),
открытие видео в QuickTime/VLC с запасным «открыть системой»
(open_video, _open_with_system). Вынесено из app.py без изменения
поведения.

Методы приложения - в AttemptMediaMixin (FreestyleParserApp наследует
его). Mixin опирается на атрибуты и методы приложения: output_folder,
get_absolute_path, log, processing, _thumb_model, _active_slowmo_factor,
_ui_slowmo_factor (processing_ui.py), _warn_if_busy/_lock_run_buttons/
_start_worker/_after_worker_ui/post_ui, update_attempt_thumbnails
(attempts_grid.py).
"""

import logging
import os
import subprocess
import sys

import cv2

import i18n
from utils import STILL_JPEG_QUALITY, imwrite_unicode, open_capture, save_still


class AttemptMediaMixin:
    """Превью, стоп-кадры и открытие попытки (см. docstring модуля)."""

    # === Превью и стоп-кадры ===

    def _preview_slowmo_factor(self):
        """Коэффициент слоумо для превью: источник истины - чекбокс+комбо"""
        return self._ui_slowmo_factor()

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
            try:
                if not cap.isOpened():
                    return False
                best = self._best_thumb_frame(cap, model)
            finally:
                # и при ошибке YOLO/чтения: иначе файл клипа остаётся открытым
                cap.release()
            if best is None:
                return self.generate_thumbnail(os.path.basename(video_path),
                                               output_path)
            # полный кадр в родном разрешении клипа - как у всех превью
            # (UI сам масштабирует для показа)
            return imwrite_unicode(output_path, best[1],
                                   [cv2.IMWRITE_JPEG_QUALITY, STILL_JPEG_QUALITY])
        except Exception as e:
            self.log(i18n.tr("Ошибка умного превью {file}: {err}",
                             file=video_path, err=e), logging.ERROR)
            return False

    @staticmethod
    def _best_thumb_frame(cap, model):
        """Лучший кадр для превью: (score, frame) или None, если
        каякер не найден ни в одном сэмпле."""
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
        return best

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
                # новое превью - во временный файл, старое заменяем только
                # при успехе: иначе неудача оставляла плитку без картинки
                tmp = jpg + '.regen.jpg'
                try:
                    if self.smart_thumbnail(name, tmp) and os.path.exists(tmp):
                        os.replace(tmp, jpg)
                finally:
                    if os.path.exists(tmp):
                        os.remove(tmp)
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
        self._lock_run_buttons()
        self._start_worker(self.regenerate_all_thumbnails)

    # === Открытие попытки во внешнем плеере ===

    @staticmethod
    def _open_with_system(path):
        """Открыть файл программой по умолчанию в ОС (запасной вариант
        плеера): Windows - os.startfile, macOS - open, Linux - xdg-open."""
        if sys.platform == 'win32':
            os.startfile(path)
        elif sys.platform == 'darwin':
            subprocess.Popen(['open', path])
        else:
            subprocess.Popen(['xdg-open', path])

    def open_video(self, filename, at_real_seconds=None):
        """Открывает видео в VLC/QuickTime; at_real_seconds - реальная секунда
        исходника (для сегментов скана), пересчитывается в файловое время."""
        abs_path = None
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
                # Скрипт открывает файл и сразу запускает воспроизведение;
                # путь - строка AppleScript: кавычки и обратный слэш экранируем, иначе
                # папка с " в имени ломала скрипт
                as_path = abs_path.replace('\\', '\\\\').replace('"', '\\"')
                applescript = f'''
                tell application "QuickTime Player"
                    activate
                    open POSIX file "{as_path}"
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
                    self._open_with_system(abs_path)
            else:  # Linux
                subprocess.Popen(['vlc', f"--start-time={t_seek:.2f}", abs_path])

            self.log(i18n.tr("Открыто видео: {file}", file=filename))
        except Exception as e:
            self.log(i18n.tr("Ошибка при открытии видео: {err}", err=str(e)))
            # Пробуем открыть файл системным способом как запасной вариант
            # (os.startfile есть только в Windows: на macOS/Linux запасной
            # вариант раньше всегда падал)
            if abs_path is None:
                return
            try:
                self._open_with_system(abs_path)
            except Exception as e2:
                self.log(i18n.tr("Не удалось открыть файл системным способом: {err}", err=str(e2)))
