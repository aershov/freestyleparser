"""Экспорт попыток по папкам атлетов (athlete_export, issue #5)."""
import os

import athlete_export as ae
import day_athletes as da


def test_safe_folder_name():
    assert ae.safe_folder_name('Анна') == 'Анна'
    assert ae.safe_folder_name('a/b:c*?') == 'a_b_c__'
    assert ae.safe_folder_name('  Петя.  ') == 'Петя'
    assert ae.safe_folder_name('CON') == 'CON_'
    assert ae.safe_folder_name('com1.txt') == 'com1.txt_'
    assert ae.safe_folder_name('') == '_'
    assert ae.safe_folder_name('///', fallback='x') == 'x'
    assert ae.safe_folder_name('..') == '_'
    assert len(ae.safe_folder_name('я' * 300)) == ae.MAX_LEN
    assert ae.safe_folder_name('a\tb\nc') == 'a_b_c'


def test_folder_names_collisions_and_existing():
    f = ae.folder_names({'u1': 'Анна', 'u2': 'анна', 'u3': 'Без имени', 'u4': 'Борис'},
                        'Без имени', existing=['БОРИС'])
    assert f[None] == 'Без имени'
    assert f['u3'] == 'Без имени (2)'                  # не сливается с неизвестными
    assert {f['u1'], f['u2']} == {'Анна', 'анна (2)'}   # разные uuid - разные папки
    assert f['u4'] == 'БОРИС'                          # уже есть в папке экспорта


def test_plan_levels():
    d = {'attempts': {}}
    da.set_attempt(d, '1.mp4', 'a', da.CONFIRMED)
    da.set_attempt(d, '2.mp4', 'a', da.SUGGESTED, 0.9, level='auto')
    da.set_attempt(d, '3.mp4', 'a', da.SUGGESTED, 0.86, level='hint')
    da.set_attempt(d, '4.mp4', 'gone', da.CONFIRMED)
    da.set_attempt(d, '5.mp4', 'old', da.CONFIRMED)
    names = ['1.mp4', '2.mp4', '3.mp4', '4.mp4', '5.mp4', '6.mp4']
    canon = {'a': 'a', 'old': 'a', 'gone': 'gone'}.get
    display = {'a': 'Анна/А'}.get
    layout = ae.plan(names, d['attempts'], display, 'Без имени', canon)
    assert layout == {'1.mp4': 'Анна_А', '2.mp4': 'Анна_А', '3.mp4': 'Без имени',
                      '4.mp4': 'Без имени', '5.mp4': 'Анна_А', '6.mp4': 'Без имени'}
    assert ae.plan_summary(layout) == [('Анна_А', 3), ('Без имени', 3)]


def test_target_name(tmp_path):
    src_dir = tmp_path / 'day'
    src_dir.mkdir()
    src = src_dir / '0001.mp4'
    src.write_bytes(b'abc')
    dst = tmp_path / 'out'
    dst.mkdir()
    assert ae.target_name(str(dst), '0001.mp4', str(src), 'day') == ('0001.mp4', True)
    # тот же файл (copy2 сохраняет время) - уже экспортирован
    import shutil
    shutil.copy2(src, dst / '0001.mp4')
    assert ae.target_name(str(dst), '0001.mp4', str(src), 'day') == ('0001.mp4', False)
    # другой файл с тем же именем (другой день) - префикс дня, затем номер
    (dst / '0001.mp4').write_bytes(b'other day')
    assert ae.target_name(str(dst), '0001.mp4', str(src), 'day') == ('day_0001.mp4', True)
    (dst / 'day_0001.mp4').write_bytes(b'x')
    assert ae.target_name(str(dst), '0001.mp4', str(src), 'day') == ('day_0001 (2).mp4', True)
    assert os.path.exists(dst / 'day_0001.mp4')
