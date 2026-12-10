"""Сетка попыток: экспорт/удаление не стартуют во время обработки,
итог удаления - по факту. Методы AttemptsGridMixin вызываются на
заглушке приложения без окна (UI-методы - пустые)."""
import os
import threading

import pytest

import attempts_grid as G


class FakeGridApp(G.AttemptsGridMixin):
    def __init__(self, folder):
        self.output_folder = str(folder)
        self.processing = False
        self.selected_attempts = set()
        self.selected_segments = set()
        self.athlete_mapping = {}
        self.attempt_assignments = {}
        self.attempt_ratings = {}
        self.athlete_segments = []
        self._segment_profiles = {}
        self.candidates = []
        self._candidates_lock = threading.RLock()
        self.sources = set()
        self.workers = []
        self.cleared_state = 0
        self.logs = []

    # --- заглушки приложения ---
    def log(self, msg, level=None):
        self.logs.append(str(msg))

    def _is_source_video(self, path):
        return os.path.basename(path) in self.sources

    def _load_profile_store(self):
        return {}

    def _save_profile_store(self, store):
        pass

    def _save_assignments(self):
        pass

    def _clear_processing_state(self):
        self.cleared_state += 1

    def _start_worker(self, target):
        self.workers.append(target)

    def _worker_alive(self):
        return False

    def _lock_run_buttons(self):
        pass

    def save_athlete_mapping(self):
        pass

    def save_ratings(self):
        pass

    def _update_selected_count(self):
        pass

    def update_attempt_thumbnails(self):
        pass

    def update_athlete_list(self):
        pass


@pytest.fixture
def grid(tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(G.messagebox, 'showinfo',
                        lambda title, msg: shown.append(str(msg)))
    monkeypatch.setattr(G.messagebox, 'showwarning',
                        lambda title, msg: shown.append(str(msg)))
    monkeypatch.setattr(G.messagebox, 'askyesno', lambda *a, **k: True)
    app = FakeGridApp(tmp_path)
    app.shown = shown
    return app


def make_clip(app, name):
    for ext in ('.mp4', '.jpg'):
        with open(os.path.join(app.output_folder,
                               os.path.splitext(name)[0] + ext), 'wb') as f:
            f.write(b'x')


def test_export_during_processing_does_not_start(grid, monkeypatch):
    """Экспорт во время обработки: предупреждение, воркер не стартует и
    флаг processing идущего прогона не трогается."""
    monkeypatch.setattr(G.filedialog, 'askdirectory',
                        lambda **k: pytest.fail('диалог не должен открываться'))
    make_clip(grid, '0001.mp4')
    grid.selected_attempts = {'0001.mp4'}
    grid.processing = True
    grid.export_selected_attempts()
    assert grid.workers == []
    assert grid.processing is True
    assert grid.shown == ['Идёт обработка - дождитесь завершения.']


def test_delete_from_player_during_processing_keeps_file(grid):
    make_clip(grid, '0001.mp4')
    grid.processing = True
    assert grid.delete_attempt_file('0001.mp4') is False
    assert os.path.exists(os.path.join(grid.output_folder, '0001.mp4'))
    assert grid.cleared_state == 0


def test_delete_selected_during_processing_keeps_files(grid):
    make_clip(grid, '0001.mp4')
    grid.selected_attempts = {'0001.mp4'}
    grid.processing = True
    grid.delete_selected_attempts()
    assert os.path.exists(os.path.join(grid.output_folder, '0001.mp4'))
    assert grid.selected_attempts == {'0001.mp4'}
    assert grid.cleared_state == 0


def test_delete_counts_only_really_deleted(grid):
    """Защищённый исходник не засчитывается в «удалено»."""
    for n in ('0001.mp4', '0002.mp4', 'SRC.mp4'):
        make_clip(grid, n)
    grid.sources = {'SRC.mp4'}
    grid.selected_attempts = {'0001.mp4', '0002.mp4', 'SRC.mp4'}
    grid.delete_selected_attempts()
    assert not os.path.exists(os.path.join(grid.output_folder, '0001.mp4'))
    assert os.path.exists(os.path.join(grid.output_folder, 'SRC.mp4'))
    assert grid.shown[-1] == ('Удалено:\nпопыток: 2\n\n'
                              'Пропущено (исходник или ошибка, см. лог): 1')


def test_delete_only_segments_reports_segments(grid):
    """Удалены только разметки - итог не «Удалено 0 попыток»."""
    grid.athlete_segments = [{'key': 'k1'}, {'key': 'k2'}]
    grid.selected_segments = {'k1'}
    grid._segment_thumb_path = lambda seg: os.path.join(
        grid.output_folder, f"seg_{seg['key']}.jpg")
    grid._save_segments = grid._save_segment_profiles = lambda: None
    grid.delete_selected_attempts()
    assert grid.athlete_segments == [{'key': 'k2'}]
    assert grid.shown[-1] == 'Удалено:\nразметок (с атлетами): 1'
