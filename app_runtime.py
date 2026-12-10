"""Запуск приложения: версия (version.txt из сборки / последний git-тег)
и защита от второго экземпляра (localhost-сокет). Вынесено из app.py
без изменения поведения."""

import os
import subprocess
import sys


def _git_version(base):
    """Последний git-тег (как build.py) - для запуска из исходников, где
    version.txt остаётся от прошлой сборки и устаревает. Молча None,
    если git нет / не репозиторий / долго."""
    try:
        kwargs = {}
        if sys.platform == 'win32':
            kwargs['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        out = subprocess.run(['git', 'describe', '--tags', '--abbrev=0'],
                             cwd=base, capture_output=True, timeout=3, **kwargs)
        v = out.stdout.decode('utf-8', 'replace').strip().lstrip('v')
        return v if out.returncode == 0 and v else None
    except Exception:
        return None


def _load_app_version():
    """Версия из version.txt, который build.py пишет из git-тега при сборке
    (в бандле). Из исходников - сначала последний git-тег, version.txt -
    запасной вариант. Fallback - 'dev'."""
    base = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
    if not getattr(sys, 'frozen', False):
        v = _git_version(base)
        if v:
            return v
    try:
        with open(os.path.join(base, 'version.txt')) as f:
            v = f.read().strip()
            if v:
                return v
    except Exception:
        pass
    return 'dev'


APP_VERSION = _load_app_version()


def _acquire_single_instance_lock():
    """Защита от второго экземпляра: медленный старт (распаковка exe,
    загрузка моделей) провоцирует повторный клик по иконке - открывалось
    два окна. Держим localhost-сокет на фиксированном порту; если занят -
    приложение уже запущено."""
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(('127.0.0.1', 54321))
        sock.listen(1)
        return sock
    except OSError:
        return None
