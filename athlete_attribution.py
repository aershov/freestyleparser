"""Профили атлетов в попытках дня (линия 2.x): attempt_profiles.npz
(нарезанные попытки) и candidate_profiles.npz (разметки скана до
нарезки), версии профилей (track/v1). Библиотека атлетов -
athlete_library.py, привязки дня - day_athletes.py.

Старая атрибутика 1.x (маппинг, авто-привязки, сегменты скана атлетов,
реестр, базовые банки, зонный профайлер) удалена; перенос старых
mapping.yaml / assignments.yaml - day_athletes.migrate_day.

Модуль лёгкий: torch/ultralytics не тянутся.
"""

import logging
import os
import threading

import numpy as np

def _versions_array(store, names):
    """Версии профилей ('track/v1' и т.п.) для npz; '' - старый профиль."""
    return np.array([str(store[n].get('version') or '') for n in names])


def _read_versions(d, n):
    """profile_version из npz; в файлах до track/v1 его нет - все ''.
    Профиль без версии считается старым (его стоит пересчитать по треку)."""
    if 'profile_version' not in getattr(d, 'files', ()):
        return [''] * n
    return [str(v) for v in d['profile_version']]


class AthleteAttribution:
    """Профили попыток и разметок одной рабочей папки (output_folder
    приложения - живой путь)."""

    def __init__(self, app):
        self._app = app  # доступ к output_folder/log (live-пути)
        self._assignments_lock = threading.Lock()   # запись candidate_profiles

    # === Профили попыток дня ===

    def load_profile_store(self):
        """Профили попыток дня: {basename: {'vest': vec, 'boat': vec}}."""
        store_file = os.path.join(self._app.output_folder, 'attempt_profiles.npz')
        if not os.path.exists(store_file):
            return {}
        # массивы читаем по одному разу: d['vest'] у NpzFile - это
        # распаковка всего массива из zip при КАЖДОМ обращении (на день
        # с 260 попытками это было ~0.3с на каждую перерисовку сетки)
        with np.load(store_file, allow_pickle=True) as d:
            names, vest, boat = d['names'], d['vest'], d['boat']
            versions = _read_versions(d, len(names))
        store = {}
        for i, n in enumerate(names):
            store[str(n)] = {'vest': vest[i], 'boat': boat[i]}
            if versions[i]:
                store[str(n)]['version'] = versions[i]
        return store

    def save_profile_store(self, store):
        store_file = os.path.join(self._app.output_folder, 'attempt_profiles.npz')
        names = list(store.keys())
        np.savez(store_file,
                 names=np.array(names),
                 vest=np.array([store[n]['vest'] for n in names]),
                 boat=np.array([store[n]['boat'] for n in names]),
                 profile_version=_versions_array(store, names))

    # === Профили разметок скана до нарезки (candidate_profiles.npz) ===

    @staticmethod
    def candidate_profile_key(file, start):
        """Ключ разметки: имя исходника + начало (как _candidate_key)."""
        return f"{os.path.basename(str(file))}@{float(start):.2f}"

    def candidate_store_file(self):
        return os.path.join(self._app.output_folder, 'candidate_profiles.npz')

    def load_candidate_profiles(self):
        """{ключ разметки: {'vest', 'boat', 'version'}} - профили атлетов
        разметок скана (athletes_enabled), для ленты «Атлеты дня» до нарезки.
        Кешируется на папку дня."""
        f = self.candidate_store_file()
        cache = getattr(self, '_cand_profiles', None)
        if cache is not None and cache[0] == f:
            return cache[1]
        store = {}
        if os.path.exists(f):
            try:
                with np.load(f, allow_pickle=False) as d:
                    versions = _read_versions(d, len(d['names']))
                    for i, n in enumerate(d['names']):
                        store[str(n)] = {'vest': d['vest'][i], 'boat': d['boat'][i]}
                        if versions[i]:
                            store[str(n)]['version'] = versions[i]
            except Exception as e:
                self._app.log(f"Ошибка загрузки профилей разметок: {e}", logging.WARNING)
        self._cand_profiles = (f, store)
        return store

    def set_candidate_profile(self, file, start, profile):
        """Сохраняет профиль разметки (из потока скана)."""
        with self._assignments_lock:
            store = self.load_candidate_profiles()
            store[self.candidate_profile_key(file, start)] = profile
            names = list(store)
            try:
                np.savez(self.candidate_store_file(), names=np.array(names),
                         vest=np.array([store[n]['vest'] for n in names]),
                         boat=np.array([store[n]['boat'] for n in names]),
                         profile_version=_versions_array(store, names))
            except Exception as e:
                self._app.log(f"Ошибка сохранения профилей разметок: {e}", logging.ERROR)

    def candidate_profile(self, file, start):
        return self.load_candidate_profiles().get(self.candidate_profile_key(file, start))

    @staticmethod
    def repair_mojibake(name):
        """Чинит имена, испорченные чтением UTF-8 как cp1251 (Windows-сборки
        до v1.3.1 писали mapping.yaml в utf-8, а читали без encoding - кириллица
        превращалась в 'ÃÂ¿ÃÂ¾ÃÂ...'). Если обратное преобразование однозначно
        удается - возвращаем чиненое имя, иначе как есть."""
        if not isinstance(name, str) or all(ord(c) < 128 for c in name):
            return name
        for enc in ('cp1251', 'cp1252'):
            try:
                return name.encode(enc).decode('utf-8')
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
        return name
