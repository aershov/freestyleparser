"""Последняя выбранная рабочая папка переживает перезапуск (с v1.3.9
по v1.3.26 выбор папки не записывался в settings.yaml)."""
import yaml

from app_settings import SettingsMixin
from day_files import DayFilesMixin


class _Entry:
    def config(self, **kw):
        pass

    def delete(self, *a):
        pass

    def insert(self, *a):
        pass


class _App(SettingsMixin, DayFilesMixin):
    def __init__(self, app_folder):
        self._app_folder = str(app_folder)
        self.entry_output = _Entry()
        self.ui = self._load_settings()

    def on_output_folder_changed(self):
        pass

    def log(self, msg, level=None):
        pass


def test_selected_folder_is_restored_after_restart(tmp_path):
    (tmp_path / 'settings.yaml').write_text(
        yaml.dump({'ui': {'language': 'en', 'last_output_folder': '/old'}}),
        encoding='utf-8')
    _App(tmp_path)._set_output_folder('/videos/Тренировка')
    ui = _App(tmp_path).ui
    assert ui['last_output_folder'] == '/videos/Тренировка'
    assert ui['language'] == 'en'


def test_first_selection_without_settings_file(tmp_path):
    _App(tmp_path)._set_output_folder('/videos/1')
    assert _App(tmp_path).ui['last_output_folder'] == '/videos/1'
