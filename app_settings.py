"""Настройки приложения (~/.FreestyleParser/settings.yaml) и
переключатель языка интерфейса в правом верхнем углу окна. Вынесено из
app.py без изменения поведения.

Методы приложения - в SettingsMixin (FreestyleParserApp наследует его).
Mixin опирается на атрибуты приложения: root, _app_folder, main_frame
(родитель переключателя языка).
"""

import os
import tkinter as tk
from tkinter import ttk

import yaml

import i18n
import ui_tr
from app_runtime import APP_VERSION


class SettingsMixin:
    """Настройки и язык интерфейса (см. docstring модуля)."""

    def _build_language_switch(self):
        """Плавающий выбор языка (RU/EN) в правом верхнем углу окна."""
        # === Плавающий выбор языка в правом верхнем углу (в титлбар ОС
        # Tkinter виджеты не помещает) - поверх пустого угла панели «Попытки» ===
        # Компактно: двухбуквенный код (RU/EN) вместо полного названия
        self.header_bar = tk.Frame(self.main_frame)
        self.header_bar.place(relx=1.0, rely=0.0, x=-12, y=4, anchor='ne')
        self.header_lang_label = tk.Label(self.header_bar, text="🌐")
        self.header_lang_label.pack(side=tk.LEFT, padx=(0, 3))
        self.lang_var = tk.StringVar(value=i18n.get_language().upper())
        self._lang_by_code = {code.upper(): code
                              for code, _ in i18n.available_languages()}
        lang_codes = sorted(self._lang_by_code)
        self.lang_menu = ttk.Combobox(
            self.header_bar, textvariable=self.lang_var, values=lang_codes,
            state='readonly', width=4)
        self.lang_menu.pack(side=tk.LEFT)
        self.lang_menu.bind('<<ComboboxSelected>>', self._on_language_selected)

    def _settings_file(self):
        return os.path.join(self._app_folder, "settings.yaml")

    def _on_language_selected(self, event=None):
        """Смена языка из шапки: применяем и запоминаем в настройках."""
        code = self._lang_by_code.get(self.lang_var.get())
        if code:
            self._apply_language(code)

    def _apply_language(self, code):
        i18n.set_language(code)
        ui = self.settings.setdefault('ui', {})
        ui['language'] = code
        self._save_settings()
        self.root.title(i18n.tr("app.title", version=APP_VERSION))
        # Рантайм-перерисовка всех запомненных виджетов и открытых окон
        ui_tr.retext(self.root)
        self.lang_var.set(code.upper())

    def _load_settings(self):
        """Настройки из ~/.FreestyleParser/settings.yaml (старый плоский формат
        с last_output_folder мигрируем)."""
        try:
            f = self._settings_file()
            if os.path.exists(f):
                with open(f, "r", encoding="utf-8") as fh:
                    data = yaml.safe_load(fh) or {}
                ui = data.get('ui') or {}
                self.settings = {'ui': ui}
                last = data.get('last_output_folder')
                if last:
                    ui.setdefault('last_output_folder', last)
                return ui
        except Exception:
            pass
        self.settings = {'ui': {}}
        return self.settings['ui']

    def _save_settings(self):
        """Сохраняет настройки (ui.*)."""
        try:
            with open(self._settings_file(), "w", encoding="utf-8") as f:
                yaml.dump({'ui': self.settings.get('ui', {})}, f,
                          allow_unicode=True)
        except Exception as e:
            print(f"Не удалось сохранить настройки: {e}")
