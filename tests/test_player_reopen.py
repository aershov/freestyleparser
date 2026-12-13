"""Плеер: переход между разметками одного исходника не открывает файл
заново; для файла, где дефолтный бэкенд не ищет (длинный AVCHD), выбор
бэкенда запоминается - повторное открытие без пробного seek на 90%."""
import cv2

import player
import utils


class FakeCap:
    opened = []

    def __init__(self, path, backend=None):
        self.path, self.backend = path, backend
        self.pos_ms = 0.0
        self.released = False
        FakeCap.opened.append((path, backend))

    def isOpened(self):
        return not self.released

    def release(self):
        self.released = True

    def get(self, prop):
        return {cv2.CAP_PROP_FPS: 25.0, cv2.CAP_PROP_FRAME_COUNT: 25000.0,
                cv2.CAP_PROP_POS_MSEC: self.pos_ms}.get(prop, 0.0)

    def set(self, prop, val):
        if prop == cv2.CAP_PROP_POS_MSEC:
            self.pos_ms = val
        elif prop == cv2.CAP_PROP_POS_FRAMES:
            self.pos_ms = val / 25.0 * 1000
        return True

    def grab(self):
        self.pos_ms += 40.0
        return True

    def read(self):
        # дефолтный бэкенд не ищет к концу файла (как у 4 ГБ .mts)
        if self.backend is None and self.pos_ms > 500_000:
            return False, None
        self.pos_ms += 40.0
        return True, object()


def _patch(monkeypatch, tmp_path):
    FakeCap.opened = []
    utils._SEEKABLE_BACKEND.clear()
    monkeypatch.setattr(utils.cv2, 'VideoCapture', FakeCap)
    files = []
    for name in ('a.MTS', 'b.MTS'):
        p = tmp_path / name
        p.write_bytes(b'x')
        files.append(str(p))
    return files


def test_seekable_backend_is_remembered(monkeypatch, tmp_path):
    a, _b = _patch(monkeypatch, tmp_path)
    c1 = utils.open_capture_seekable(a)
    assert c1.backend is not None          # дефолт не прошёл пробу
    n_first = len(FakeCap.opened)
    assert n_first >= 2
    c2 = utils.open_capture_seekable(a)
    assert c2.backend == c1.backend
    assert len(FakeCap.opened) == n_first + 1   # сразу нужный бэкенд


class _Top:
    def title(self, *_):
        pass

    def lift(self):
        pass

    def after_cancel(self, *_):
        pass


class _App:
    def next_attempt_after(self, _k):
        return None


def _bare_player(path):
    p = player.VideoPreviewPopup.__new__(player.VideoPreviewPopup)
    p.app, p.top, p.factor = _App(), _Top(), 1
    p.athlete_key = None
    p.playing = False
    p._after_id = None
    p._disarm_delete = lambda: None
    p.cap = utils.open_capture_seekable(path)
    p._cap_path, p._cap_fps = path, 25.0
    return p


def test_next_mark_in_same_file_reuses_capture(monkeypatch, tmp_path):
    a, b = _patch(monkeypatch, tmp_path)
    p = _bare_player(b)
    cap = p.cap
    n = len(FakeCap.opened)
    p._load_video(b, 120.0)
    p._load_video(b, 300.0)
    assert p.cap is cap and len(FakeCap.opened) == n
    assert abs(p.cap.pos_ms - 300_000) < 1
    p._load_video(a, 10.0)                  # другой файл - открывается
    assert p.cap is not cap and cap.released
