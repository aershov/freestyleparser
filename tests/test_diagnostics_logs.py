"""Кнопка «🩺»: скрытая панель логов открывается, первая строка в логе -
сразу, до фоновой проверки ffmpeg."""
import pytest

import diagnostics as D
import window_ui as W


class _Root:
    def after(self, ms, fn):
        fn()


class _Text:
    def __init__(self):
        self.seen = []

    def see(self, index):
        self.seen.append(index)


class _App(D.DiagnosticsMixin, W.WindowUiMixin):
    def __init__(self, visible):
        self.root = _Root()
        self.log_text = _Text()
        self._logs_visible = visible
        self.toggles = 0
        self.logs = []

    def _toggle_logs(self):
        self.toggles += 1
        self._logs_visible = not self._logs_visible

    def log(self, message, level=None):
        self.logs.append(message)

    def _ffmpeg_diagnostics_thread(self):
        pass


@pytest.mark.parametrize('visible, toggles, scrolled', [
    (False, 1, ['end']),  # скрыта - открыть и прокрутить к концу
    (True, 0, []),        # открыта - не трогать
])
def test_diagnostics_shows_logs(visible, toggles, scrolled):
    app = _App(visible)
    app.run_ffmpeg_diagnostics()
    assert app._logs_visible
    assert app.toggles == toggles
    assert app.log_text.seen == scrolled
    assert app.logs == ['Диагностика запущена, проверяю ffmpeg...']
