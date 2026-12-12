"""Точка продолжения прогона и поток нарезки (processing_run.py):
конец файла коммитит нарезчик после последней попытки файла, точка не
откатывается назад, после «Стоп» остаток очереди не режется и файл не
коммитится."""
import os
import queue
from types import SimpleNamespace

import pytest
import yaml

import processing_run as P


class _App(P.ProcessingRunMixin):
    def __init__(self, folder, files):
        self.output_folder = str(folder)
        self.selected_files = [os.path.join(self.output_folder, f) for f in files]
        self.processing = True
        self._run_last_number = 0
        self._progress_percent = 0.0
        self.cut = []
        self.processed = []
        self.logs = []

    def log(self, msg, level=None):
        self.logs.append(str(msg))

    def _mark_processed(self, video_path, strategy):
        self.processed.append((os.path.basename(video_path), strategy))

    def _cut_attempt_now(self, attempt):
        # как настоящая нарезка: коммит точки продолжения по попытке
        self.cut.append(attempt.number)
        fi = self._run_file_index(attempt.source_video)
        self._save_processing_state('attempts', fi, float(attempt.end),
                                    attempt.number)
        self._run_last_number = attempt.number
        return True


def _attempt(app, file_index, number, start, end):
    return SimpleNamespace(source_video=app.selected_files[file_index],
                           number=number, start=start, end=end)


def _state(app):
    with open(app._processing_state_file(), encoding='utf-8') as fh:
        return yaml.safe_load(fh)


@pytest.fixture
def app(tmp_path):
    return _App(tmp_path, ['a.mp4', 'b.mp4'])


def _run_queue(app, items):
    q = queue.Queue()
    for it in items:
        q.put(it)
    q.put(None)
    app._cut_queue_worker(q, 'attempts')


def test_file_done_commits_after_its_attempts(app):
    _run_queue(app, [
        _attempt(app, 0, 1, 10, 20),
        P._FileDone(0, app.selected_files[0]),
        _attempt(app, 1, 2, 5, 15),
    ])
    assert app.cut == [1, 2]
    assert app.processed == [('a.mp4', 'attempts')]
    st = _state(app)
    # последняя нарезанная попытка во втором файле - точка там,
    # а не откат к первому файлу
    assert (st['file_index'], st['pos'], st['number']) == (1, 15.0, 2)


def test_state_never_goes_back_within_run(app):
    app._save_processing_state('attempts', 1, 0.0, 3)
    app._save_processing_state('attempts', 0, 99.0, 2)   # опоздавшая запись
    st = _state(app)
    assert (st['file_index'], st['pos'], st['number']) == (1, 0.0, 3)
    app._save_processing_state('attempts', 1, 12.0, 4)
    assert _state(app)['pos'] == 12.0


def test_clear_state_resets_monotonic_guard(app):
    app._save_processing_state('attempts', 1, 50.0, 3)
    app._clear_processing_state()
    app._save_processing_state('attempts', 0, 5.0, 1)
    assert _state(app)['file_index'] == 0


def test_stop_skips_rest_and_does_not_commit_file(app):
    first = _attempt(app, 0, 1, 10, 20)
    second = _attempt(app, 0, 2, 30, 40)
    q = queue.Queue()
    q.put(first)

    real_cut = app._cut_attempt_now

    def cut_then_stop(attempt):
        ok = real_cut(attempt)
        app.processing = False          # «Стоп» во время нарезки
        return ok

    app._cut_attempt_now = cut_then_stop
    q.put(second)
    q.put(P._FileDone(0, app.selected_files[0]))
    q.put(None)
    app._cut_queue_worker(q, 'attempts')
    assert app.cut == [1]
    assert app.processed == []
    st = _state(app)
    # «Продолжить» начнёт с первого файла после нарезанной попытки №1
    assert (st['file_index'], st['pos'], st['number']) == (0, 20.0, 1)


def test_cut_error_does_not_block_file_commit(app):
    def boom(attempt):
        raise RuntimeError("ffmpeg упал")

    app._cut_attempt_now = boom
    _run_queue(app, [_attempt(app, 0, 1, 10, 20),
                     P._FileDone(0, app.selected_files[0])])
    assert app.processed == [('a.mp4', 'attempts')]
    assert any('ffmpeg упал' in m for m in app.logs)


class _Btn:
    def __init__(self):
        self.cfg = {}

    def config(self, **kw):
        self.cfg.update(kw)


class _StartApp(_App):
    """Заглушка для start_processing: всё, что дальше проверки занятости,
    не должно вызываться."""

    def __init__(self, folder):
        super().__init__(folder, ['a.mp4'])
        self.processing = False
        self.scan_running = False
        self.cut_running = False
        self.calls = []
        self.button_process = _Btn()
        self.button_restart = _Btn()
        self.button_stop = _Btn()

    def _sync_params_from_ui(self):
        self.calls.append('sync')

    def _sync_progress_area(self):
        pass


def test_start_refused_while_old_worker_finishes(tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(P.messagebox, 'showinfo', lambda t, m: shown.append(m))
    app = _StartApp(tmp_path)
    app._worker_thread = SimpleNamespace(is_alive=lambda: True)  # после «Стоп»
    app.start_processing(force_restart=True)
    assert app.calls == []
    assert shown == ['Идёт обработка - дождитесь завершения.']


@pytest.mark.parametrize('flag', ['processing', 'scan_running', 'cut_running'])
def test_start_refused_while_busy(tmp_path, monkeypatch, flag):
    monkeypatch.setattr(P.messagebox, 'showinfo', lambda t, m: None)
    app = _StartApp(tmp_path)
    setattr(app, flag, True)
    app.start_processing()
    assert app.calls == []


def test_run_buttons_lock_and_release(tmp_path):
    app = _StartApp(tmp_path)
    app._lock_run_buttons()
    assert app.button_process.cfg['state'] == 'disabled'
    assert app.button_restart.cfg['state'] == 'disabled'
    assert app.button_stop.cfg['state'] == 'normal'
    app.update_process_button_state = lambda: None
    app._apply_sources_state = lambda: None
    app.update_cut_button_state = lambda: None
    app._after_worker_ui(False)
    assert app.button_process.cfg['state'] == 'normal'
    assert app.button_restart.cfg['state'] == 'normal'
    assert app.button_stop.cfg['state'] == 'disabled'
