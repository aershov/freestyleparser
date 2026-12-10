"""Чистые функции day_files: папки дней, наличие исходников, processed.yaml."""
import datetime
import os

import yaml

import day_files as D


def _mkdirs(base, names):
    for n in names:
        os.makedirs(os.path.join(base, n))


def test_list_day_folders_order(tmp_path):
    _mkdirs(tmp_path, ['2026-05-01', '2026-06-15 вечер', 'Zeta', 'alpha',
                       '.hidden', '2025-12-31'])
    (tmp_path / '2026-07-01.txt').write_text('не папка')
    assert D.list_day_folders(str(tmp_path)) == [
        '2026-06-15 вечер', '2026-05-01', '2025-12-31', 'alpha', 'Zeta']


def test_list_day_folders_missing_base(tmp_path):
    assert D.list_day_folders(str(tmp_path / 'nope')) == []


def test_day_folder_dates(tmp_path):
    _mkdirs(tmp_path, ['2026-05-01', '2026-06-15 вечер', 'misc', '2026-13-01'])
    (tmp_path / '2026-07-01').write_text('файл, не папка')
    assert D.day_folder_dates(str(tmp_path)) == {datetime.date(2026, 5, 1)}
    assert D.day_folder_dates(str(tmp_path / 'nope')) == set()


def test_sources_state(tmp_path):
    a = tmp_path / 'a.MTS'
    a.write_bytes(b'')
    b = str(tmp_path / 'b.MTS')
    assert D.sources_state([]) == ('none', 0, 0)
    assert D.sources_state([None]) == ('none', 0, 0)
    assert D.sources_state([b]) == ('missing', 1, 1)
    assert D.sources_state([str(a), b]) == ('partial', 1, 2)
    assert D.sources_state([str(a), None]) == ('ok', 0, 1)
    assert D.available_sources([str(a), b, None]) == [str(a)]


def test_is_same_file_in(tmp_path):
    f = str(tmp_path / 'v' / '0001.MTS')
    rel = os.path.relpath(f)
    assert D.is_same_file_in(rel, [f])
    assert not D.is_same_file_in(str(tmp_path / '0002.MTS'), [f])
    assert not D.is_same_file_in(f, [])


def test_load_processed(tmp_path):
    path = D.processed_path(str(tmp_path))
    assert path == os.path.join(str(tmp_path), 'processed.yaml')
    assert D.load_processed(path) == {}
    data = {'CAM1.MTS': {'strategy': 'manual', 'when': '2026-05-01T10:00:00'}}
    with open(path, 'w', encoding='utf-8') as fh:
        yaml.dump(data, fh, allow_unicode=True)
    assert D.load_processed(path) == data
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('a: [unclosed\n')
    assert D.load_processed(path) == {}  # битый файл не роняет
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('')
    assert D.load_processed(path) == {}


class _Host(D.DayFilesMixin):
    """Минимальный хост mixin: папка дня + выбранные файлы, без UI."""

    def __init__(self, folder, files):
        self.output_folder = str(folder)
        self.selected_files = list(files)
        self.candidates = []
        self.athlete_segments = []
        self.logs = []

    def log(self, msg, level=None):
        self.logs.append(str(msg))


def test_processed_marks_roundtrip(tmp_path):
    host = _Host(tmp_path, ['/v/CAM1.MTS', '/v/CAM2.MTS'])
    assert not host._folder_has_work()
    host._mark_processed('/v/CAM1.MTS', 'manual')
    host._mark_processed('/other/CAM3.MTS', 'attempts')
    assert host._is_processed('/v/CAM1.MTS', 'manual')
    assert not host._is_processed('/v/CAM1.MTS', 'attempts')
    assert host._folder_has_work()
    assert not os.path.exists(host._processed_file() + '.tmp')
    # «Начать заново» снимает отметки только выбранных файлов
    host._clear_processed_marks()
    assert set(host._load_processed()) == {'CAM3.MTS'}


def test_file_is_done_by_candidates_and_segments(tmp_path):
    host = _Host(tmp_path, [])
    host.candidates = [{'file': '/v/CAM1.MTS'}]
    host.athlete_segments = [{'file': '/v/CAM2.MTS'}]
    assert host._file_is_done('CAM1.MTS')
    assert host._file_is_done('CAM2.MTS')
    assert not host._file_is_done('CAM3.MTS')
