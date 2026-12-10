"""Чистые функции day_files: папки дней, наличие исходников, processed.yaml."""
import datetime
import os

import pytest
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


def _video(folder, name, size):
    """Файл-исходник заданного размера (содержимое не важно)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(b'x' * size)
    return str(path)


def _write_processed(folder, data):
    with open(D.processed_path(str(folder)), 'w', encoding='utf-8') as fh:
        yaml.dump(data, fh, allow_unicode=True)


def test_processed_key(tmp_path):
    f = _video(tmp_path / 'card', '00011.MTS', 7)
    assert D.processed_key(f) == '00011.MTS|7'
    assert D.processed_key(str(tmp_path / 'nope.MTS')) is None


def test_processed_marks_roundtrip(tmp_path):
    day = tmp_path / 'day'
    day.mkdir()
    cam1 = _video(tmp_path / 'v', 'CAM1.MTS', 10)
    cam2 = _video(tmp_path / 'v', 'CAM2.MTS', 20)
    cam3 = _video(tmp_path / 'other', 'CAM3.MTS', 30)
    host = _Host(day, [cam1, cam2])
    assert not host._folder_has_work()
    host._mark_processed(cam1, 'manual')
    host._mark_processed(cam3, 'attempts')
    data = host._load_processed()
    assert set(data) == {'CAM1.MTS|10', 'CAM3.MTS|30'}
    assert D.processed_mark(data, cam1)['strategy'] == 'manual'
    assert D.processed_mark(data, cam2) is None
    assert host._folder_has_work()
    assert not os.path.exists(host._processed_file() + '.tmp')
    # «Начать заново» снимает отметки только выбранных файлов
    host._clear_processed_marks()
    assert set(host._load_processed()) == {'CAM3.MTS|30'}


def test_same_name_different_cards(tmp_path):
    """Два 00011.MTS с разных карт (разный размер) - разные отметки."""
    day = tmp_path / 'day'
    day.mkdir()
    a = _video(tmp_path / 'LUMIX', '00011.MTS', 100)
    b = _video(tmp_path / 'SONY', '00011.MTS', 200)
    host = _Host(day, [a, b])
    host._mark_processed(a, 'manual')
    data = host._load_processed()
    assert D.processed_mark(data, a) is not None
    assert D.processed_mark(data, b) is None
    # та же карта под другой точкой монтирования - та же отметка
    a2 = _video(tmp_path / 'LUMIX 1', '00011.MTS', 100)
    assert D.processed_mark(data, a2) is not None


def test_legacy_marks_by_name(tmp_path):
    """Старый формат (ключ - имя файла) читается как отметка для любого
    файла с этим именем; снимается «Начать заново»; новая отметка его не
    трогает."""
    day = tmp_path / 'day'
    day.mkdir()
    a = _video(tmp_path / 'LUMIX', '00011.MTS', 100)
    b = _video(tmp_path / 'SONY', '00011.MTS', 200)
    old = {'00011.MTS': {'strategy': 'manual', 'when': '2026-05-01T10:00:00'}}
    _write_processed(day, old)
    host = _Host(day, [a])
    data = host._load_processed()
    assert D.processed_mark(data, a) == old['00011.MTS']
    assert D.processed_mark(data, b) == old['00011.MTS']
    host._mark_processed(a, 'attempts')
    data = host._load_processed()
    assert set(data) == {'00011.MTS', '00011.MTS|100'}
    assert D.processed_mark(data, a)['strategy'] == 'attempts'
    host._clear_processed_marks()
    assert host._load_processed() == {}


def test_missing_source_marks(tmp_path):
    """Файла нет на диске (флешка вынута): отметка ищется по имени -
    «имя|любой размер» или старая запись; «Начать заново» снимает все
    «имя|*»; отметка после прогона - по одному имени."""
    day = tmp_path / 'day'
    day.mkdir()
    gone = str(tmp_path / 'LUMIX' / '00011.MTS')
    data = {'00011.MTS|100': {'strategy': 'manual'},
            '00012.MTS|5': {'strategy': 'manual'}}
    assert D.processed_mark(data, gone) == {'strategy': 'manual'}
    assert D.processed_mark({'00011.MTS': {'strategy': 'x'}}, gone) == {'strategy': 'x'}
    assert D.processed_mark({}, gone) is None
    assert D.drop_processed_marks(data, gone)
    assert set(data) == {'00012.MTS|5'}
    assert not D.drop_processed_marks(data, gone)
    host = _Host(day, [gone])
    host._mark_processed(gone, 'manual')
    assert set(host._load_processed()) == {'00011.MTS'}


@pytest.mark.parametrize('text', ['a: [unclosed\n', '- 1\n- 2\n', 'just text\n', ''])
def test_processed_broken_or_foreign(tmp_path, text):
    """Битый/чужой processed.yaml не роняет ни чтение, ни новую отметку."""
    day = tmp_path / 'day'
    day.mkdir()
    with open(D.processed_path(str(day)), 'w', encoding='utf-8') as fh:
        fh.write(text)
    a = _video(tmp_path / 'v', 'CAM1.MTS', 3)
    host = _Host(day, [a])
    assert host._load_processed() == {}
    host._mark_processed(a, 'manual')
    assert set(host._load_processed()) == {'CAM1.MTS|3'}


def test_file_is_done_by_candidates_and_segments(tmp_path):
    host = _Host(tmp_path, [])
    host.candidates = [{'file': '/v/CAM1.MTS'}]
    host.athlete_segments = [{'file': '/v/CAM2.MTS'}]
    assert host._file_is_done('CAM1.MTS')
    assert host._file_is_done('CAM2.MTS')
    assert not host._file_is_done('CAM3.MTS')
