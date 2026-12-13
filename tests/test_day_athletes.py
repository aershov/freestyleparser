"""Привязки попыток дня 2.x: day_athletes (athletes.yaml) и миграция
mapping.yaml / assignments.yaml."""
import pytest
import yaml

import day_athletes as da
from athlete_library import AthleteLibrary


@pytest.fixture
def lib(tmp_path):
    return AthleteLibrary(str(tmp_path / 'app'))


@pytest.fixture
def day(tmp_path):
    d = tmp_path / 'day'
    d.mkdir()
    return d


def write_yaml(path, data):
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding='utf-8')


def test_load_save_roundtrip(day, lib):
    data = da.load_day(str(day))
    assert data == {'schema': 1, 'attempts': {}}
    a = lib.create('Ёлка')
    da.set_attempt(data, 'attempt_001.mp4', a, da.SUGGESTED, 0.81234)
    da.save_day(str(day), data)
    back = da.load_day(str(day))
    assert back['attempts']['attempt_001.mp4'] == {
        'athlete': a, 'status': 'suggested', 'sim': 0.812}
    with pytest.raises(ValueError):
        da.set_attempt(data, 'x.mp4', a, 'maybe')


def test_migrate_day(day, lib):
    oleg = lib.create('Олег')
    write_yaml(day / 'mapping.yaml', {
        'Иван': ['a1.mp4', 'sub\\a2.mp4'],
        'Олег': ['a3.mp4'],
        'Пустой': []})
    write_yaml(day / 'assignments.yaml', {
        'a1.mp4': {'athlete': 'Олег', 'sim': 0.9, 'second': 0.5},   # уже подтверждён
        'a4.mp4': {'athlete': 'Мария', 'sim': 0.77, 'second': 0.4}})
    assert da.migrate_day(str(day), lib) == 4
    att = da.load_day(str(day))['attempts']
    ivan = lib.find_by_name('Иван')
    assert att['a1.mp4'] == {'athlete': ivan, 'status': 'confirmed', 'sim': None}
    assert att['a2.mp4']['athlete'] == ivan
    assert att['a3.mp4']['athlete'] == oleg
    assert att['a4.mp4'] == {'athlete': lib.find_by_name('Мария'),
                             'status': 'suggested', 'sim': 0.77}
    assert lib.find_by_name('Пустой') is not None
    assert (day / 'mapping.yaml').exists() and (day / 'assignments.yaml').exists()

    n_athletes = len(lib.athletes())
    assert da.migrate_day(str(day), lib) == 0
    assert da.load_day(str(day))['attempts'] == att
    assert len(lib.athletes()) == n_athletes


def test_migrate_day_keeps_user_changes(day, lib):
    write_yaml(day / 'mapping.yaml', {'Иван': ['a1.mp4']})
    da.migrate_day(str(day), lib)
    data = da.load_day(str(day))
    del data['attempts']['a1.mp4']
    da.save_day(str(day), data)
    assert da.migrate_day(str(day), lib) == 0
    assert da.load_day(str(day))['attempts'] == {}


def test_migrate_day_mojibake(day, lib):
    broken = 'Мария'.encode('utf-8').decode('cp1251')
    write_yaml(day / 'mapping.yaml', {broken: ['a1.mp4']})
    da.migrate_day(str(day), lib)
    assert lib.find_by_name('Мария') is not None


def test_migrate_empty_day(day, lib):
    assert da.migrate_day(str(day), lib) == 0
    assert not (day / da.FILE_NAME).exists()
