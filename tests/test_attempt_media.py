"""Превью попыток: «Обновить превью» не теряет старое превью при неудаче,
умное превью закрывает клип и при ошибке."""
import os

import attempt_media as M


class _App(M.AttemptMediaMixin):
    def __init__(self, folder):
        self.output_folder = str(folder)
        self.processing = True
        self.logs = []
        self.ui = []
        self._thumb_model = object()

    def get_absolute_path(self, p):
        return os.path.join(self.output_folder, p)

    def log(self, msg, level=None):
        self.logs.append(str(msg))

    def post_ui(self, fn):
        self.ui.append(fn)

    def _after_worker_ui(self, busy):
        pass

    def update_attempt_thumbnails(self):
        pass


def _clip(tmp_path, name='0001'):
    (tmp_path / f'{name}.mp4').write_bytes(b'x')
    jpg = tmp_path / f'{name}.jpg'
    jpg.write_bytes(b'old')
    return jpg


def test_regenerate_keeps_old_thumbnail_on_failure(tmp_path):
    jpg = _clip(tmp_path)
    app = _App(tmp_path)
    app.smart_thumbnail = lambda name, out: False
    app.regenerate_all_thumbnails()
    assert jpg.read_bytes() == b'old'
    assert sorted(os.listdir(tmp_path)) == ['0001.jpg', '0001.mp4']


def test_regenerate_replaces_thumbnail_on_success(tmp_path):
    jpg = _clip(tmp_path)
    app = _App(tmp_path)

    def ok(name, out):
        with open(out, 'wb') as f:
            f.write(b'new')
        return True
    app.smart_thumbnail = ok
    app.regenerate_all_thumbnails()
    assert jpg.read_bytes() == b'new'
    assert sorted(os.listdir(tmp_path)) == ['0001.jpg', '0001.mp4']


class _Cap:
    released = False

    def isOpened(self):
        return True

    def get(self, prop):
        return 25.0

    def read(self):
        raise RuntimeError('boom')

    def release(self):
        self.released = True


def test_smart_thumbnail_releases_capture_on_error(tmp_path, monkeypatch):
    cap = _Cap()
    monkeypatch.setattr(M, 'open_capture', lambda p: cap)
    app = _App(tmp_path)
    assert app.smart_thumbnail('0001.mp4', str(tmp_path / '0001.jpg')) is False
    assert cap.released
    assert any('boom' in m for m in app.logs)
