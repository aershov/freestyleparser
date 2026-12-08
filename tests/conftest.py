"""Общие фикстуры pytest.

Тесты гоняются без дисплея и без torch/ultralytics: app.py импортируется
(tkinter + cv2 + PIL), но окно не создаётся - методы работы с файлами дня
вызываются на лёгкой заглушке приложения (FakeDayApp ниже).
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import i18n  # noqa: E402


@pytest.fixture(autouse=True)
def russian_ui():
    """Исходный язык: tr() возвращает русский ключ - тесты не зависят от
    языка, выбранного на машине разработчика."""
    prev = i18n.get_language()
    i18n.set_language('ru', notify=False)
    yield
    i18n.set_language(prev, notify=False)


class _Var:
    """Минимальная замена tk.*Var (get/set без Tk)."""

    def __init__(self, value=None):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


@pytest.fixture
def day_app(tmp_path):
    """Заглушка приложения над папкой дня tmp_path: настоящие методы
    загрузки/сохранения файлов дня из FreestyleParserApp, UI-методы -
    пустые."""
    import app as A
    from utils import DEFAULT_PROCESSING_PARAMS

    class FakeDayApp:
        load_processing_config = A.FreestyleParserApp.load_processing_config
        save_processing_config = A.FreestyleParserApp.save_processing_config
        load_ratings = A.FreestyleParserApp.load_ratings
        save_ratings = A.FreestyleParserApp.save_ratings
        _set_selected_files = A.FreestyleParserApp._set_selected_files
        _sync_ui_from_params = A.FreestyleParserApp._sync_ui_from_params
        _sync_params_from_ui = A.FreestyleParserApp._sync_params_from_ui
        get_relative_path = A.FreestyleParserApp.get_relative_path

        def __init__(self, folder):
            self.output_folder = str(folder)
            self.processing_config_file = os.path.join(self.output_folder,
                                                       "processing.yaml")
            self.processing_params = DEFAULT_PROCESSING_PARAMS.copy()
            self.param_vars = {}
            self.roi = None
            self.roi_mode = "rectangle"
            self.selected_files = []
            self.attempt_ratings = {}
            self.strategy_var = _Var('')
            self.slowmo_var = _Var(False)
            self.slowmo_factor_ui = 1
            self.logs = []

        # --- UI-заглушки ---
        def log(self, msg, level=None):
            self.logs.append(str(msg))

        def _render_file_list(self):
            pass

        def _refresh_strategy_values(self):
            pass

        def _update_strategy_hint(self):
            pass

        def _strategy_display(self, code):
            return code

        def _strategy(self):
            return self.strategy_var.get() or 'manual'

        def _set_slowmo_ui(self, factor):
            self.slowmo_factor_ui = max(1, int(factor))
            self.slowmo_var.set(self.slowmo_factor_ui > 1)

        def _ui_slowmo_factor(self):
            return self.slowmo_factor_ui if self.slowmo_var.get() else 1

    return FakeDayApp(tmp_path)
