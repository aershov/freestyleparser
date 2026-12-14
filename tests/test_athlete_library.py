"""Библиотека атлетов 2.x: athlete_library.AthleteLibrary."""
import numpy as np
import pytest

import athlete_library as al
from athlete_library import AthleteLibrary


def vec(seed, boat_bin=0):
    rng = np.random.default_rng(seed)
    v = rng.random(al.VEST_DIM)
    b = np.zeros(al.BOAT_DIM)
    b[boat_bin] = 1.0
    return v, b


@pytest.fixture
def lib(tmp_path):
    return AthleteLibrary(str(tmp_path))


def test_create_rename_forget(lib, tmp_path):
    a = lib.create('Иван')
    b = lib.create('Пётр')
    assert lib.name(a) == 'Иван'
    lib.rename(a, 'Иван Иванов')
    lib.add_sample(a, *vec(1))
    lib2 = AthleteLibrary(str(tmp_path))
    assert lib2.name(a) == 'Иван Иванов'
    assert lib2.find_by_name('иван иванов') == a
    assert len(lib2.samples(a)['vest']) == 1

    lib2.link(b, 'local', a)
    lib2.forget(a)
    assert a not in lib2.athletes()
    assert lib2.athletes()[b]['same_as'] == []
    assert not (tmp_path / 'athletes' / f'{a}.npz').exists()
    with pytest.raises(al.UnknownAthleteError):
        lib2.samples(a)


def test_find_by_name_oldest_and_missing(lib):
    assert lib.find_by_name('Никто') is None
    a = lib.create('Аня')
    lib.create('Аня')
    assert lib.find_by_name(' аня ') == a


def test_set_me_exclusive(lib):
    a, b = lib.create('A'), lib.create('B')
    lib.set_me(a)
    lib.set_me(b)
    assert lib.me() == b
    assert not lib.athletes()[a]['is_me']
    lib.set_me(None)
    assert lib.me() is None


def test_sample_limit_keeps_best_then_newest(lib):
    a = lib.create('A')
    for i in range(al.MAX_SAMPLES + 5):
        q = 0.5 if i < 10 else 1.0
        lib.add_sample(a, *vec(i), quality=q)
    s = lib.samples(a)
    assert len(s['vest']) == al.MAX_SAMPLES
    # 15 образцов quality=1.0 + 5 самых свежих из quality=0.5 (i=5..9)
    assert sorted(s['quality']).count(1.0) == 15
    kept_low = [v for v, q in zip(s['vest'], s['quality']) if q == 0.5]
    expect = [vec(i)[0] for i in range(5, 10)]
    assert all(np.allclose(x, y) for x, y in zip(kept_low, expect))


def test_empty_reid_sample_skipped_and_shape_checked(lib):
    a = lib.create('A')
    v = np.zeros(al.VEST_DIM)
    v[:10] = 1
    assert lib.add_sample(a, v, None) is False
    assert len(lib.samples(a)['vest']) == 0
    with pytest.raises(ValueError):
        lib.add_sample(a, np.ones(10), None)


def test_feature_version_filter(lib, monkeypatch):
    a = lib.create('A')
    monkeypatch.setattr(al, 'FEATURE_VERSION', 'old/v0')
    lib.add_sample(a, *vec(1))
    monkeypatch.undo()
    lib.add_sample(a, *vec(2))
    s = lib.samples(a)
    assert len(s['vest']) == 1
    assert np.allclose(s['vest'][0], vec(2)[0])


def test_export_import_bank(tmp_path):
    src = AthleteLibrary(str(tmp_path / 'src'))
    a = src.create('Мария')
    src.index['athletes'][a]['consent'] = {'by': 'Мария', 'date': '2026-12-01',
                                            'method': 'устно'}
    src.add_sample(a, *vec(1, 3))
    src.add_sample(a, *vec(2, 3))
    path = str(tmp_path / 'club.npz')
    bank_id = src.export_bank([a], path, 'Клуб', 'Тренер')

    meta = AthleteLibrary.read_bank(path)['meta']
    assert meta['athletes'][0]['consent']['method'] == 'устно'
    assert meta['feature_version'] == al.FEATURE_VERSION

    dst = AthleteLibrary(str(tmp_path / 'dst'))
    assert dst.import_bank(path) == bank_id
    assert (tmp_path / 'dst' / 'athletes' / 'banks' / f'{bank_id}.npz').exists()
    assert dst.athletes() == {}          # образцы банка не вливаются в личных
    mb = dst.matching_banks()
    key = f'{bank_id}:{a}'
    assert mb[key]['name'] == 'Мария' and mb[key]['source'] == bank_id
    assert len(mb[key]['vest']) == 2
    assert np.isclose(np.linalg.norm(mb[key]['vest'][0]), 1.0)
    assert np.isclose(mb[key]['boat'][0].sum(), 1.0)


def test_bank_replace_newer_and_refuse_older(tmp_path):
    src = AthleteLibrary(str(tmp_path / 'src'))
    a = src.create('A')
    src.add_sample(a, *vec(1))
    p1, p2 = str(tmp_path / 'v1.npz'), str(tmp_path / 'v2.npz')
    bid = src.export_bank([a], p1, 'Bank', 'me', version=1)
    b = src.create('B')
    src.add_sample(b, *vec(2))
    src.export_bank([a, b], p2, 'Bank', 'me', version=2, bank_id=bid)

    dst = AthleteLibrary(str(tmp_path / 'dst'))
    dst.import_bank(p1)
    assert len(dst.matching_banks()) == 1
    dst.import_bank(p2)
    assert len(dst.banks()) == 1 and dst.banks()[0]['version'] == 2
    assert len(dst.matching_banks()) == 2
    with pytest.raises(al.BankVersionError) as e:
        dst.import_bank(p1)
    assert e.value.installed == 2 and e.value.offered == 1
    with pytest.raises(al.BankVersionError):
        dst.import_bank(p2)              # та же версия - тоже отказ


def test_bank_format_error(tmp_path, lib):
    bad = tmp_path / 'bad.npz'
    bad.write_bytes(b'not a zip')
    with pytest.raises(al.BankFormatError):
        lib.import_bank(str(bad))


def test_remove_bank_drops_samples(tmp_path):
    src = AthleteLibrary(str(tmp_path / 'src'))
    a = src.create('A')
    src.add_sample(a, *vec(1))
    p = str(tmp_path / 'b.npz')
    bid = src.export_bank([a], p, 'B', 'me')
    dst = AthleteLibrary(str(tmp_path / 'dst'))
    dst.import_bank(p)
    assert dst.matching_banks()
    assert dst.remove_bank(bid)
    assert dst.matching_banks() == {}
    assert not (tmp_path / 'dst' / 'athletes' / 'banks' / f'{bid}.npz').exists()
    assert AthleteLibrary(str(tmp_path / 'dst')).banks() == []


def test_same_as_merges_bank_samples(tmp_path):
    src = AthleteLibrary(str(tmp_path / 'src'))
    a = src.create('Коля')
    src.add_sample(a, *vec(1))
    src.add_sample(a, *vec(2))
    p = str(tmp_path / 'b.npz')
    bid = src.export_bank([a], p, 'B', 'me')

    dst = AthleteLibrary(str(tmp_path / 'dst'))
    dst.import_bank(p)
    me = dst.create('Николай')
    dst.add_sample(me, *vec(3))
    dst.link(me, bid, a)
    dst.link(me, bid, a)                 # повтор не дублирует
    assert len(dst.athletes()[me]['same_as']) == 1
    mb = dst.matching_banks()
    assert set(mb) == {me}               # атлет банка отдельно не идёт
    assert len(mb[me]['vest']) == 3 and mb[me]['source'] == 'local'
    dst.unlink(me, bid, a)
    mb = dst.matching_banks()
    assert set(mb) == {me, f'{bid}:{a}'}


def test_bank_priority_dedup(tmp_path):
    src = AthleteLibrary(str(tmp_path / 'src'))
    a = src.create('A')
    src.add_sample(a, *vec(1))
    p1, p2 = str(tmp_path / '1.npz'), str(tmp_path / '2.npz')
    b1 = src.export_bank([a], p1, 'first', 'me')
    b2 = src.export_bank([a], p2, 'second', 'me')
    dst = AthleteLibrary(str(tmp_path / 'dst'))
    dst.import_bank(p1)
    dst.import_bank(p2)
    assert set(dst.matching_banks()) == {f'{b1}:{a}'}
    dst.set_bank_priority(b2, -1)
    assert set(dst.matching_banks()) == {f'{b2}:{a}'}
    # свой же экспорт, импортированный обратно, не дублирует локального
    src.import_bank(p1)
    assert set(src.matching_banks()) == {a}


def test_matching_banks_compatible_with_attempt_athlete_sim(lib):
    from athlete_attribution import AthleteAttribution
    a = lib.create('A')
    v, b = vec(7, 5)
    lib.add_sample(a, v, b)
    attr = AthleteAttribution.__new__(AthleteAttribution)
    profile = {'vest': v / np.linalg.norm(v), 'boat': b}
    sim, reid = attr.attempt_athlete_sim(profile, lib.matching_banks()[a])
    assert reid == pytest.approx(1.0)
    assert sim == pytest.approx(1.0)


def test_migrate_registry_idempotent(tmp_path, lib):
    old = tmp_path / 'athlete_registry.npz'
    v1, b1 = vec(1)
    v2, b2 = vec(2)
    v3, b3 = vec(3)
    np.savez(str(old), names=np.array(['Иван', 'Иван', 'Олег']),
             vest=np.array([v1, v2, v3]), boat=np.array([b1, b2, b3]))
    existing = lib.create('Олег')
    assert lib.migrate_registry(str(old)) == 3
    assert old.exists()
    ivan = lib.find_by_name('Иван')
    assert len(lib.samples(ivan)['vest']) == 2
    assert lib.find_by_name('Олег') == existing
    assert len(lib.athletes()) == 2

    lib2 = AthleteLibrary(str(tmp_path))
    assert lib2.migrate_registry(str(old)) == 0
    assert len(lib2.athletes()) == 2
    assert len(lib2.samples(ivan)['vest']) == 2


def test_migrate_registry_missing_file(lib, tmp_path):
    assert lib.migrate_registry(str(tmp_path / 'nope.npz')) == 0
    assert 'registry' not in lib.index['migrations']


def test_version_key():
    assert al._version_key('1.10') > al._version_key('1.9')
    assert al._version_key(2) > al._version_key('1.9.9')
    assert al._version_key('1.0') == al._version_key(1)


def test_sample_source_and_remove(tmp_path):
    lib = AthleteLibrary(str(tmp_path))
    aid = lib.create('Анна')
    v = np.zeros(al.VEST_DIM)
    v[al.HSV_DIM:] = 1.0
    lib.add_sample(aid, v, None, source='d/a@1.00')
    lib.add_sample(aid, v, None, source='d/b@2.00')
    lib.add_sample(aid, v, None)
    assert lib.sample_count(aid) == 3
    assert lib.remove_samples(aid, ['d/a@1.00', 'x', '']) == 1
    assert lib.sample_count(aid) == 2
    assert lib.remove_samples(aid, []) == 0


def test_old_samples_file_without_source(tmp_path):
    lib = AthleteLibrary(str(tmp_path))
    aid = lib.create('Анна')
    v = np.zeros(al.VEST_DIM)
    v[al.HSV_DIM:] = 1.0
    lib.add_sample(aid, v, None)
    f = lib._samples_file(aid)
    with np.load(f) as d:
        old = {k: d[k] for k in d.files if k != 'source'}
    np.savez(f, **old)
    assert lib.sample_count(aid) == 1
    lib.add_sample(aid, v, None, source='d/a@1.00')
    assert lib.remove_samples(aid, ['d/a@1.00']) == 1 and lib.sample_count(aid) == 1
