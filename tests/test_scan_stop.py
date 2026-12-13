"""Остановка скана: process_video закрывает заранее открытый следующий файл.
Без torch/ultralytics и видео: YOLO, открытие файлов и сэмплы - заглушки."""
import importlib.util
import os
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _SyncThread:
    """Фоновое открытие выполняется сразу - к остановке файл уже открыт."""

    def __init__(self, target, args=(), daemon=None):
        self._run = lambda: target(*args)

    def start(self):
        self._run()


class _Cap:
    def __init__(self):
        self.released = False

    def isOpened(self):
        return True

    def get(self, _prop):
        return 30.0

    def release(self):
        self.released = True


@pytest.fixture
def scan(tmp_path, monkeypatch):
    """Скан двух файлов: run(...) запускает process_video, caps - открытые
    файлы по имени."""
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=None))
    spec = importlib.util.spec_from_file_location(
        'splitter_under_test', os.path.join(ROOT, 'splitter.py'))
    sp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sp)

    files = [str(tmp_path / n) for n in ('a.mp4', 'b.mp4')]
    for f in files:
        open(f, 'w').close()
    ns = SimpleNamespace(caps={}, broken=set(), sample_result=True)

    def open_capture(path):
        name = os.path.basename(path)
        if name in ns.broken:
            raise OSError(name)
        ns.caps[name] = _Cap()
        return ns.caps[name]

    class Detector:
        attempt_number = 1

        def __init__(self, *args, **kwargs):
            pass

        def process_sample(self, _sec, _frame):
            return ns.sample_result

        def finish(self):
            return None

    monkeypatch.setattr(sp, 'KEYFRAME_SCAN', False)
    monkeypatch.setattr(sp, 'threading', SimpleNamespace(Thread=_SyncThread))
    monkeypatch.setattr(sp, 'open_capture', open_capture)
    monkeypatch.setattr(sp, '_seek_sample_iter',
                        lambda *a, **k: iter([(0.0, None, 0, 1)]))
    monkeypatch.setattr(sp, '_Detector', Detector)
    monkeypatch.setattr(sp, '_MultiDetector', Detector)
    ns.run = lambda keep_going: sp.process_video(
        files, None, None, 1, model=object(), scan_mode=True,
        should_continue=lambda: keep_going, log_fn=lambda *a: None)
    return ns


def test_stop_releases_prefetched_file(scan):
    scan.run(keep_going=False)
    assert scan.caps['a.mp4'].released
    assert scan.caps['b.mp4'].released


def test_stop_from_callback_releases_prefetched_file(scan):
    scan.sample_result = False  # остановка замечена при сохранении разметки
    scan.run(keep_going=True)
    assert scan.caps['b.mp4'].released


def test_stop_when_next_file_failed_to_open(scan):
    scan.broken.add('b.mp4')
    scan.run(keep_going=False)
    assert scan.caps['a.mp4'].released
