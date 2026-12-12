"""Логи и диагностика: логгер приложения (файл дня processing.log,
стабильный ~/.FreestyleParser/app.log, панель «Логи» в GUI через
GuiLogHandler), метод log, диагностика исходника (кодек, fps, GOP) и
кнопка «🩺» - проверка ffmpeg и стримингового пайпа скана. Вынесено из
app.py без изменения поведения.

Методы приложения - в DiagnosticsMixin (FreestyleParserApp наследует его).
Mixin опирается на атрибуты приложения: root, log_text (панель логов),
logger, output_folder, _app_folder, selected_files, get_absolute_path и
APP_VERSION (атрибут класса приложения - версия в первой строке лога).
"""

import json
import logging
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk

import i18n
from utils import get_ffmpeg_path, get_ffprobe_path, open_capture

MAX_LOG_LINES = 200
# Период выгрузки очередей (лог, вызовы UI из рабочих потоков) в главном
# потоке, мс
UI_PUMP_MS = 50


class DiagnosticsMixin:
    """Логгер, log() и диагностика ffmpeg/исходников (см. docstring модуля)."""

    # === Очереди рабочие потоки -> главный поток ===
    # Tk нельзя трогать из рабочих потоков: root.after из чужого потока
    # ждёт главный поток, и если главный в этот момент сам пишет в лог
    # (ждёт lock хендлера, занятый рабочим), оба висят навсегда - кейс
    # «зависание после Стоп». Поэтому рабочие потоки только кладут в
    # очереди, главный выгружает их по таймеру.

    def _init_ui_queues(self):
        """Очереди строк лога и вызовов UI. Вызывать в __init__ до
        запуска любых потоков."""
        self._log_queue = queue.Queue()
        self._ui_calls = queue.Queue()

    def post_ui(self, fn):
        """Выполнить fn в главном потоке (безопасно из любого потока)."""
        self._ui_calls.put(fn)

    def _start_ui_pump(self):
        """Запуск таймера выгрузки очередей (после setup_ui)."""
        self.root.after(UI_PUMP_MS, self._pump_ui)

    def _pump_ui(self):
        """Главный поток: строки лога - в панель «Логи», затем отложенные
        вызовы UI. Таймер живёт и при ошибке внутри вызова."""
        try:
            lines = []
            while True:
                try:
                    lines.append(self._log_queue.get_nowait())
                except queue.Empty:
                    break
            if lines:
                self._append_log_lines(lines)
            while True:
                try:
                    fn = self._ui_calls.get_nowait()
                except queue.Empty:
                    break
                try:
                    fn()
                except Exception as e:
                    print(f"Ошибка отложенного вызова UI: {e}")
        except tk.TclError:
            return  # окно закрыто
        try:
            self.root.after(UI_PUMP_MS, self._pump_ui)
        except (tk.TclError, RuntimeError):
            pass

    def _append_log_lines(self, lines):
        """Дописывает строки в панель логов, держит не больше MAX_LOG_LINES."""
        text = self.log_text
        text.configure(state='normal')
        text.insert(tk.END, '\n'.join(lines) + '\n')
        total = int(text.index('end-1c').split('.')[0])
        if total > MAX_LOG_LINES:
            text.delete('1.0', f'{total - MAX_LOG_LINES}.0')
        text.see(tk.END)
        text.configure(state='disabled')

    def setup_logger(self):
        """Настройка логгера"""
        self.logger = logging.getLogger('FreestyleParser')
        self.logger.setLevel(logging.INFO)

        # Форматтер для логов
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

        # Хендлер для файла: лог текущей папки дня + стабильный app.log
        # (при смене папки дня лог из папки первой сессии терялся бы)
        log_file = os.path.join(self.output_folder, "processing.log")
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
        self._day_log_handler = file_handler
        try:
            os.makedirs(self._app_folder, exist_ok=True)
            stable_handler = logging.FileHandler(
                os.path.join(self._app_folder, "app.log"))
            stable_handler.setFormatter(formatter)
            self.logger.addHandler(stable_handler)
        except OSError:
            pass

        # Хендлер для GUI
        self.gui_handler = GuiLogHandler(self)
        self.gui_handler.setFormatter(formatter)
        self.logger.addHandler(self.gui_handler)

        # версия - первой строкой: пользователь копирует лог вместе с ней
        self.logger.info("FreestyleParser v%s (Python %s)",
                         self.APP_VERSION, sys.version.split()[0])

    def _redirect_day_log(self):
        """Перенаправляет день-хендлер логгера в текущую папку дня:
        setup_logger вызывается один раз, без этого логи всех дней
        падали в processing.log папки первой сессии."""
        if not self.logger:
            return
        try:
            new_path = os.path.abspath(
                os.path.join(self.output_folder, "processing.log"))
            h = getattr(self, '_day_log_handler', None)
            if h is not None and getattr(h, 'baseFilename', None) == new_path:
                return
            if h is not None:
                self.logger.removeHandler(h)
                h.close()
            fh = logging.FileHandler(new_path)
            fh.setFormatter(logging.Formatter(
                '%(asctime)s - %(levelname)s - %(message)s'))
            self.logger.addHandler(fh)
            self._day_log_handler = fh
        except OSError:
            pass

    def log(self, message, level=logging.INFO):
        """Добавляет сообщение в лог"""
        if self.logger:
            self.logger.log(level, message)

    def _log_source_diagnostics(self, video_path):
        """Диагностика исходника в лог: разрешение, fps, кодек, длительность,
        размер, GOP (кадров между I-кадрами) — влияет на скорость скана."""
        try:
            r = subprocess.run(
                [get_ffprobe_path(), '-v', 'error', '-select_streams', 'v:0',
                 '-show_entries',
                 'stream=codec_name,width,height,avg_frame_rate:format=duration,size',
                 '-of', 'json', self.get_absolute_path(video_path)],
                capture_output=True, text=True, timeout=60)
            info = json.loads(r.stdout or '{}')
            st = (info.get('streams') or [{}])[0]
            fmt = info.get('format') or {}
            w, h = st.get('width'), st.get('height')
            fps = st.get('avg_frame_rate') or ''
            if '/' in fps:
                num, den = fps.split('/')
                fps = f"{float(num) / float(den):.2f}" if float(den) else '?'
            dur = float(fmt.get('duration') or 0)
            size = float(fmt.get('size') or 0)
            gop = self._probe_gop(video_path)
            self.log(i18n.tr("  Файл: {wxh}, {fps} fps, {codec}, "
                             "{dur:.0f} мин, {gb:.1f} ГБ, GOP={gop} кадров",
                             wxh=f"{w}x{h}", fps=fps or '?',
                             codec=st.get('codec_name', '?'),
                             dur=dur / 60.0, gb=size / 1e9, gop=gop or '?'))
        except Exception as e:
            self.log(i18n.tr("  Диагностика файла недоступна: {err}", err=e),
                     logging.WARNING)

    def _probe_gop(self, video_path):
        """Размер GOP: кадров между первыми I-кадрами (по первым 300 кадрам)."""
        r = subprocess.run(
            [get_ffprobe_path(), '-v', 'error', '-read_intervals', '%+#300',
             '-select_streams', 'v:0', '-show_entries', 'frame=pict_type',
             '-of', 'csv=p=0', self.get_absolute_path(video_path)],
            capture_output=True, text=True, timeout=60)
        types = [l.strip().rstrip(',') for l in r.stdout.splitlines()
                 if l.strip().rstrip(',')]
        i_idx = [i for i, t in enumerate(types) if t == 'I']
        return (i_idx[1] - i_idx[0]) if len(i_idx) >= 2 else (
            i_idx[0] if i_idx else None)

    def run_ffmpeg_diagnostics(self):
        """Кнопка «🩺»: проверяет ffmpeg на выбранных файлах - версия и
        отдаёт ли он I-кадры через стриминговый пайп (-skip_frame nokey,
        как в скане). Фон - чтобы не морозить UI. Весь вывод идёт в лог,
        поэтому скрытая панель логов открывается, а первая строка пишется
        сразу, до запуска ffmpeg."""
        self._show_logs()
        self.log(i18n.tr("Диагностика запущена, проверяю ffmpeg..."))
        threading.Thread(target=self._ffmpeg_diagnostics_thread, daemon=True).start()

    def _ffmpeg_diagnostics_thread(self):
        try:
            files = [f for f in (self.selected_files or []) if isinstance(f, str)]
            ffmpeg = get_ffmpeg_path()
            if not ffmpeg or not os.path.isfile(ffmpeg):
                self.log(i18n.tr("Диагностика: ffmpeg не найден в bin/ - "
                                 "стриминговый скан и нарезка не будут работать"),
                         logging.ERROR)
                return
            try:
                ver = subprocess.run([ffmpeg, '-version'], capture_output=True,
                                     timeout=30)
                first = ver.stdout.decode('utf-8', 'replace').splitlines()
                self.log(i18n.tr("Диагностика ffmpeg: {ver}",
                                 ver=first[0] if first else '?'))
            except Exception as e:
                self.log(i18n.tr("Диагностика: ffmpeg -version упал: {err}", err=e),
                         logging.ERROR)
                return
            if not files:
                self.log(i18n.tr("Диагностика: выберите файлы - проверю I-кадры "
                                 "через стриминговый пайп (10с на файл)"))
                return
            for path in files[:3]:
                self._ffmpeg_stream_check(path)
        except Exception as e:
            self.log(i18n.tr("Диагностика: ошибка {err}", err=e), logging.ERROR)

    def _ffmpeg_stream_check(self, video_path, probe_sec=10):
        """Стриминговый пайп скана на файле: сколько I-кадров ffmpeg отдаёт
        за первые probe_sec секунд (кейс v1.3.22: 0 кадров - пустой прогон)."""
        name = os.path.basename(video_path)
        src = self.get_absolute_path(video_path)
        ffmpeg = get_ffmpeg_path()
        try:
            cap = open_capture(src)
            cap.release()
            cmd = [ffmpeg, '-hide_banner', '-nostdin', '-skip_frame', 'nokey',
                   '-i', src, '-t', str(probe_sec),
                   '-vf', 'showinfo,scale=320:-2', '-f', 'null', '-']
            r = subprocess.run(cmd, capture_output=True, timeout=180)
            stderr = r.stderr.decode('utf-8', 'replace')
            n_iframes = stderr.count('pts_time:')
            self.log(i18n.tr("Диагностика {file} ({sec}с): {n} I-кадров "
                             "через стриминговый пайп",
                             file=name, sec=probe_sec, n=n_iframes))
            if n_iframes > 0:
                self.log(i18n.tr("  Стриминговый скан на этом файле работает"))
            else:
                self.log(i18n.tr("  ВНИМАНИЕ: I-кадров нет (код {code}) - "
                                 "стриминговый скан не работает, скан уйдёт "
                                 "в seek-фолбэк", code=r.returncode),
                         logging.WARNING)
                for line in stderr.strip().splitlines()[-5:]:
                    self.log(f"  ffmpeg: {line}")
        except Exception as e:
            self.log(i18n.tr("Диагностика {file}: ошибка {err}", file=name, err=e),
                     logging.ERROR)


class GuiLogHandler(logging.Handler):
    """Обработчик логов для GUI: только кладёт строку в очередь приложения
    (вызывается под lock хендлера из любого потока - никаких вызовов Tk
    здесь), в панель её переносит главный поток (_pump_ui)."""
    def __init__(self, app):
        super().__init__()
        self.app = app

    def emit(self, record):
        try:
            self.app._log_queue.put(self.format(record))
        except Exception:
            self.handleError(record)
