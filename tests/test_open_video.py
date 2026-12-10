"""open_video: запасной вариант «открыть системой» работает на всех ОС
(раньше вызывал os.startfile, которого нет на macOS/Linux)."""
import pytest

import app as A


class _App:
    _open_with_system = staticmethod(A.FreestyleParserApp._open_with_system)
    open_video = A.FreestyleParserApp.open_video

    def __init__(self, folder):
        self.folder = str(folder)
        self._active_slowmo_factor = 1
        self.logs = []

    def get_absolute_path(self, p):
        return p if p.startswith('/') else f"{self.folder}/{p}"

    def log(self, msg, level=None):
        self.logs.append(str(msg))


@pytest.mark.parametrize('platform, cmd', [('darwin', 'open'), ('linux', 'xdg-open')])
def test_open_with_system_command(monkeypatch, platform, cmd):
    calls = []
    monkeypatch.setattr(A.sys, 'platform', platform)
    monkeypatch.setattr(A.subprocess, 'Popen', lambda args, **k: calls.append(args))
    A.FreestyleParserApp._open_with_system('/x/0001.mp4')
    assert calls == [[cmd, '/x/0001.mp4']]


def test_linux_without_vlc_falls_back_to_xdg_open(tmp_path, monkeypatch):
    clip = tmp_path / '0001.mp4'
    clip.write_bytes(b'x')
    calls = []

    def popen(args, **k):
        if args[0] == 'vlc':
            raise FileNotFoundError('vlc')
        calls.append(args)

    monkeypatch.setattr(A.sys, 'platform', 'linux')
    monkeypatch.setattr(A.subprocess, 'Popen', popen)
    app = _App(tmp_path)
    app.open_video('0001.mp4')
    assert calls == [['xdg-open', str(clip)]]
    assert not any('системным способом' in m for m in app.logs)
