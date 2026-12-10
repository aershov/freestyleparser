"""open_video: запасной вариант «открыть системой» работает на всех ОС
(раньше вызывал os.startfile, которого нет на macOS/Linux)."""
import pytest

import attempt_media as A


class _App(A.AttemptMediaMixin):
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
    A.AttemptMediaMixin._open_with_system('/x/0001.mp4')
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


def test_macos_applescript_escapes_quotes(tmp_path, monkeypatch):
    folder = tmp_path / 'dir "q"'
    folder.mkdir()
    clip = folder / '0001.mp4'
    clip.write_bytes(b'x')
    calls = []
    monkeypatch.setattr(A.sys, 'platform', 'darwin')
    monkeypatch.setattr(A.subprocess, 'Popen', lambda args, **k: calls.append(args))
    _App(folder).open_video('0001.mp4')
    script = calls[0][2]
    assert calls[0][:2] == ['osascript', '-e']
    escaped = str(clip).replace('"', '\\"')
    assert f'open POSIX file "{escaped}"' in script
