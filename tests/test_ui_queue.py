"""Логи и вызовы UI из рабочих потоков идут через очереди (diagnostics.py):
GuiLogHandler.emit не трогает Tk, главный поток выгружает очереди в _pump_ui.
Раньше emit делал root.after под lock хендлера, и запись в лог из главного
потока во время прогона вешала приложение (кейс «зависание после Стоп»)."""
import logging
import threading

import diagnostics as D


class _NoTk:
    """root, к которому нельзя обращаться из emit."""

    def __getattr__(self, name):
        raise AssertionError(f"emit обратился к Tk: root.{name}")


class _Root:
    def __init__(self):
        self.scheduled = []

    def after(self, ms, fn):
        self.scheduled.append(fn)


class _Text:
    """Минимальная замена tk.Text для _append_log_lines."""

    def __init__(self):
        self.lines = []

    def configure(self, **kw):
        pass

    def insert(self, index, text):
        self.lines.extend(text.split('\n')[:-1])

    def index(self, idx):
        assert idx == 'end-1c'
        return f"{len(self.lines) + 1}.0"

    def delete(self, start, end):
        n = int(end.split('.')[0]) - 1
        del self.lines[:n]

    def see(self, index):
        pass


class _App(D.DiagnosticsMixin):
    def __init__(self, root):
        self.root = root
        self.log_text = _Text()
        self._init_ui_queues()


def _logger(app, name):
    logger = logging.getLogger(name)
    logger.handlers[:] = []
    logger.propagate = False
    logger.setLevel(logging.INFO)
    logger.addHandler(D.GuiLogHandler(app))
    app.logger = logger
    return logger


def test_emit_only_enqueues():
    app = _App(_NoTk())
    _logger(app, 'test.ui_queue.emit')
    app.log("строка")
    assert app._log_queue.get_nowait() == "строка"


def test_worker_and_main_logging_do_not_deadlock():
    app = _App(_NoTk())
    _logger(app, 'test.ui_queue.deadlock')

    def worker():
        for i in range(2000):
            app.log(f"worker {i}")

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    for i in range(2000):
        app.log(f"main {i}")
    t.join(timeout=10)
    assert not t.is_alive()
    assert app._log_queue.qsize() == 4000


def test_pump_moves_log_and_calls_and_trims():
    root = _Root()
    app = _App(root)
    for i in range(D.MAX_LOG_LINES + 30):
        app._log_queue.put(f"l{i}")
    called = []
    app.post_ui(lambda: called.append(1))
    app.post_ui(lambda: 1 / 0)            # ошибка вызова не роняет таймер
    app.post_ui(lambda: called.append(2))
    app._pump_ui()
    assert called == [1, 2]
    assert len(app.log_text.lines) == D.MAX_LOG_LINES
    assert app.log_text.lines[-1] == f"l{D.MAX_LOG_LINES + 29}"
    assert root.scheduled == [app._pump_ui]
