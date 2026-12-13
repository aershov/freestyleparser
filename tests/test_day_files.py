"""Совместимость файлов папки дня: старые тренировки должны открываться
после любых правок. Фикстуры повторяют реальные поколения форматов
processing.yaml (по истории проекта), значения синтетические."""
import os
import textwrap

import numpy as np
import pytest
import yaml

POLY = [[5.0, 97.0], [8.0, 53.0], [12.0, 43.0], [62.5, 36.0], [99.0, 56.0]]


def write(folder, name, text):
    path = os.path.join(folder, name)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(textwrap.dedent(text))
    return path


def write_cfg(folder, cfg):
    """processing.yaml так, как его пишет приложение (yaml.dump)."""
    with open(os.path.join(folder, 'processing.yaml'), 'w', encoding='utf-8') as f:
        yaml.dump({'processing-config': cfg}, f, allow_unicode=True)


# --- processing.yaml: поколения формата -------------------------------------

def test_processing_gen1_only_params_and_polygon(day_app, tmp_path):
    """Самый старый формат: 5 параметров + полигон, без режима/слоумо/файлов."""
    write_cfg(tmp_path, {
        'params': {'attempt_end_padding': 0.5, 'attempt_start_padding': 2.0,
                   'min_attempt_duration': 5.0, 'min_detection_strength': 0.5,
                   'min_pause_duration': 3.0},
        'roi': {'polygon': POLY},
        'roi_mode': 'polygon',
    })
    day_app.load_processing_config()
    assert day_app.roi == POLY
    assert day_app.roi_mode == 'polygon'
    assert day_app.processing_params['min_attempt_duration'] == 5.0
    assert day_app.processing_params['attempt_end_padding'] == 0.5
    # отсутствующие в файле параметры остаются по умолчанию
    from utils import DEFAULT_PROCESSING_PARAMS
    assert day_app.processing_params['scan_interval'] == DEFAULT_PROCESSING_PARAMS['scan_interval']
    assert day_app.selected_files == []
    assert day_app.slowmo_factor_ui == 1


def test_processing_gen2_slowmo_quarter_without_factor(day_app, tmp_path):
    """slowmo_quarter без slowmo_factor (до появления выбора 1/2,1/4,1/8)
    означает 1/4."""
    write_cfg(tmp_path, {
        'params': {'min_attempt_duration': 4.0, 'scan_interval': 2.5,
                   'scan_threshold': 0.25},
        'roi': {'polygon': POLY},
        'roi_mode': 'polygon',
        'slowmo_quarter': True,
        'strategy': 'manual',
    })
    day_app.load_processing_config()
    assert day_app.slowmo_factor_ui == 4
    assert day_app.strategy_var.get() == 'manual'
    assert day_app.processing_params['scan_interval'] == 2.5


def test_processing_current_format(day_app, tmp_path):
    write_cfg(tmp_path, {
        'params': {'attempt_end_padding': 0.5, 'attempt_start_padding': 2.0,
                   'min_attempt_duration': 4.0, 'min_detection_strength': 0.5,
                   'min_pause_duration': 3.0, 'precise_analysis_fps': 3.0,
                   'precise_left_margin': 3.5, 'reid_embed_rate': 5.0,
                   'scan_interval': 1.0, 'scan_threshold': 0.25},
        'roi': {'polygon': POLY},
        'roi_mode': 'polygon',
        'scan_keyframes_only': True,
        'selected_files': ['/videos/CAM10.MTS', '/videos/CAM2.MTS'],
        'slowmo_factor': 2,
        'slowmo_quarter': True,
        'strategy': 'attempts',
    })
    day_app.load_processing_config()
    assert day_app.roi == POLY
    assert day_app.slowmo_factor_ui == 2
    assert day_app.strategy_var.get() == 'attempts'
    # натуральная сортировка: CAM2 раньше CAM10
    assert day_app.selected_files == ['/videos/CAM2.MTS', '/videos/CAM10.MTS']


@pytest.mark.parametrize('legacy, expected', [('auto', 'attempts'),
                                              ('athletes', 'manual')])
def test_processing_legacy_strategy_codes(day_app, tmp_path, legacy, expected):
    write(tmp_path, 'processing.yaml', f"""\
        processing-config:
          strategy: {legacy}
        """)
    day_app.load_processing_config()
    assert day_app.strategy_var.get() == expected


def test_processing_unknown_strategy_ignored(day_app, tmp_path):
    write(tmp_path, 'processing.yaml', """\
        processing-config:
          strategy: something_new
        """)
    day_app.strategy_var.set('manual')
    day_app.load_processing_config()
    assert day_app.strategy_var.get() == 'manual'


def test_processing_rectangle_dict(day_app, tmp_path):
    write(tmp_path, 'processing.yaml', """\
        processing-config:
          roi:
            rectangle: [10.0, 20.0, 90.0, 80.0]
          roi_mode: rectangle
        """)
    day_app.load_processing_config()
    assert day_app.roi == (10.0, 20.0, 90.0, 80.0)
    assert day_app.roi_mode == 'rectangle'


def test_processing_legacy_list_rectangle(day_app, tmp_path):
    """Старейший формат: roi - плоский список из 4 чисел."""
    write(tmp_path, 'processing.yaml', """\
        processing-config:
          roi: [10, 20, 90, 80]
        """)
    day_app.load_processing_config()
    assert day_app.roi == (10, 20, 90, 80)
    assert day_app.roi_mode == 'rectangle'


@pytest.mark.parametrize('bad', ['abc', '2,5', None, '', True, [1, 2]])
def test_processing_non_numeric_param_falls_back_to_default(day_app, tmp_path, bad):
    """Нечисловое значение параметра (ручная правка processing.yaml) не
    роняет открытие дня: значение по умолчанию + запись в лог."""
    from utils import DEFAULT_PROCESSING_PARAMS
    write_cfg(tmp_path, {'params': {'min_pause_duration': bad,
                                    'min_attempt_duration': '4.5',
                                    'scan_threshold': 0.4},
                         'roi': {'polygon': POLY}})
    day_app.processing_params['min_pause_duration'] = 9.0  # значение прошлого дня
    day_app.load_processing_config()
    p = day_app.processing_params
    assert p['min_pause_duration'] == DEFAULT_PROCESSING_PARAMS['min_pause_duration']
    assert p['min_attempt_duration'] == 4.5  # числовая строка принимается, как раньше
    assert p['scan_threshold'] == 0.4
    assert day_app.roi == POLY  # остальное прочитано
    assert any('min_pause_duration' in m for m in day_app.logs)


def test_processing_params_empty_section(day_app, tmp_path):
    """«params:» без значений (None) - параметры не трогаются."""
    write(tmp_path, 'processing.yaml', """\
        processing-config:
          params:
          roi_mode: polygon
        """)
    before = dict(day_app.processing_params)
    day_app.load_processing_config()
    assert day_app.processing_params == before


def test_processing_flipped_rectangle_normalized(day_app, tmp_path):
    """Прямоугольник, нарисованный справа налево / снизу вверх, мог попасть
    в файл перевёрнутым (L > R, T > B) - при чтении нормализуется."""
    write_cfg(tmp_path, {'roi': {'rectangle': [75.0, 83.0, 25.0, 20.0]},
                         'roi_mode': 'rectangle'})
    day_app.load_processing_config()
    assert day_app.roi == (25.0, 20.0, 75.0, 83.0)
    write(tmp_path, 'processing.yaml', """\
        processing-config:
          roi: [90, 80, 10, 20]
        """)
    day_app.load_processing_config()
    assert day_app.roi == (10, 20, 90, 80)


def test_processing_legacy_list_polygon(day_app, tmp_path):
    write_cfg(tmp_path, {'roi': POLY})
    day_app.load_processing_config()
    assert day_app.roi == POLY
    assert day_app.roi_mode == 'polygon'


def test_processing_flat_polygon_is_repaired(day_app, tmp_path):
    """Полигон, сохранённый «плоско» [x1,y1,x2,y2,...], склеивается в пары."""
    flat = [v for p in POLY for v in p]
    write(tmp_path, 'processing.yaml', "processing-config:\n  roi:\n    polygon:\n"
          + ''.join(f"    - {v}\n" for v in flat))
    day_app.load_processing_config()
    assert day_app.roi == POLY
    assert day_app.roi_mode == 'polygon'
    assert any('плоском формате' in m for m in day_app.logs)


def test_processing_broken_polygon_ignored(day_app, tmp_path):
    write(tmp_path, 'processing.yaml', """\
        processing-config:
          roi:
            polygon: [1, 2, 3]
        """)
    day_app.load_processing_config()
    assert day_app.roi is None
    assert any('Некорректный ROI' in m for m in day_app.logs)


def test_processing_roi_none_keeps_saved_mode(day_app, tmp_path):
    write(tmp_path, 'processing.yaml', """\
        processing-config:
          roi: null
          roi_mode: polygon
        """)
    day_app.load_processing_config()
    assert day_app.roi is None
    assert day_app.roi_mode == 'polygon'


@pytest.mark.parametrize('text', ['', '# только комментарий\n', 'other-section: 1\n'])
def test_processing_empty_or_foreign_file(day_app, tmp_path, text):
    write(tmp_path, 'processing.yaml', text)
    day_app.load_processing_config()  # не падает
    assert day_app.roi is None


def test_processing_missing_file(day_app):
    day_app.load_processing_config()  # не падает, ничего не меняет
    assert day_app.roi is None


@pytest.mark.parametrize('roi, mode', [
    ([[1.5, 2.5], [50.0, 2.5], [50.0, 60.0], [1.5, 60.0]], 'polygon'),
    ([(1.5, 2.5), (50.0, 2.5), (50.0, 60.0)], 'polygon'),  # точки-кортежи
    ((10.0, 20.0, 90.0, 80.0), 'rectangle'),
    (None, 'polygon'),
])
def test_processing_roundtrip(day_app, tmp_path, roi, mode):
    """save -> load возвращает то же состояние (и файл читается yaml.safe_load:
    tuple в yaml - python/tuple-тег, который safe_load не прочитает)."""
    day_app.roi = roi
    day_app.roi_mode = mode
    day_app.processing_params['min_attempt_duration'] = 7.0
    day_app.slowmo_var.set(True)
    day_app.slowmo_factor_ui = 8
    day_app.strategy_var.set('attempts')
    day_app.selected_files = ['/v/b.MTS', '/v/a.MTS', None]
    day_app.save_processing_config()

    with open(day_app.processing_config_file, encoding='utf-8') as f:
        raw = yaml.safe_load(f)
    cfg = raw['processing-config']
    assert cfg['selected_files'] == ['/v/b.MTS', '/v/a.MTS']
    assert cfg['slowmo_factor'] == 8 and cfg['slowmo_quarter'] is True

    fresh = type(day_app)(tmp_path)
    fresh.load_processing_config()
    if roi is None:
        assert fresh.roi is None
    elif mode == 'rectangle':
        assert fresh.roi == tuple(roi)
    else:
        assert fresh.roi == [list(p) for p in roi]
    assert fresh.roi_mode == mode
    assert fresh.processing_params['min_attempt_duration'] == 7.0
    assert fresh.slowmo_factor_ui == 8
    assert fresh.strategy_var.get() == 'attempts'
    assert fresh.selected_files == ['/v/a.MTS', '/v/b.MTS']


# --- ratings.yaml -----------------------------------------------------------

def test_ratings_load_existing(day_app, tmp_path):
    write(tmp_path, 'ratings.yaml', """\
        0006.mp4:
          down: false
          up: true
        0017.mp4:
          down: true
          up: false
        """)
    day_app.load_ratings()
    assert day_app.attempt_ratings == {'0006.mp4': {'up': True, 'down': False},
                                       '0017.mp4': {'up': False, 'down': True}}


@pytest.mark.parametrize('text', ['', '{}\n'])
def test_ratings_empty(day_app, tmp_path, text):
    write(tmp_path, 'ratings.yaml', text)
    day_app.load_ratings()
    assert day_app.attempt_ratings == {}


def test_ratings_missing_and_broken(day_app, tmp_path):
    day_app.attempt_ratings = {'x': 1}
    day_app.load_ratings()
    assert day_app.attempt_ratings == {}
    write(tmp_path, 'ratings.yaml', "0001.mp4: [unclosed\n")
    day_app.load_ratings()  # битый файл не роняет открытие дня
    assert day_app.attempt_ratings == {}
    assert day_app.logs


def test_ratings_roundtrip(day_app, tmp_path):
    day_app.attempt_ratings = {'0001.mp4': {'up': True, 'down': False},
                               '0002.mp4': {'up': False, 'down': False}}
    day_app.save_ratings()
    fresh = type(day_app)(tmp_path)
    fresh.load_ratings()
    assert fresh.attempt_ratings == day_app.attempt_ratings


# --- атлеты: mapping.yaml и профили попыток ----------------------------------

class _AttrHost:
    def __init__(self, folder, app_folder=None):
        self.output_folder = str(folder)
        self._app_folder = str(app_folder or folder)
        self.logs = []

    def log(self, msg, level=None):
        self.logs.append(str(msg))

    def get_relative_path(self, path):
        return os.path.relpath(path, self.output_folder) if os.path.isabs(path) else path


def test_mapping_mojibake_and_dead_links(tmp_path):
    """mapping.yaml старых Windows-сборок (кириллица, прочитанная как cp1251)
    чинится; привязки к удалённым попыткам убираются, атлет остаётся."""
    from athlete_attribution import AthleteAttribution
    (tmp_path / '0001.mp4').write_bytes(b'')
    broken = 'Петр'.encode('utf-8').decode('cp1251')
    with open(tmp_path / 'mapping.yaml', 'w', encoding='utf-8') as f:
        yaml.dump({broken: ['0001.mp4', '0099.mp4'], 'Anna': ['0099.mp4']}, f,
                  allow_unicode=True)
    attr = AthleteAttribution(_AttrHost(tmp_path))
    attr.load_athlete_mapping()
    assert attr.athlete_mapping == {'Петр': ['0001.mp4'], 'Anna': []}


def test_profile_store_roundtrip(tmp_path):
    from athlete_attribution import AthleteAttribution
    attr = AthleteAttribution(_AttrHost(tmp_path))
    assert attr.load_profile_store() == {}
    rng = np.random.default_rng(0)
    store = {f'{i:04d}.mp4': {'vest': rng.random(16), 'boat': rng.random(18)}
             for i in range(1, 6)}
    attr.save_profile_store(store)
    loaded = attr.load_profile_store()
    assert set(loaded) == set(store)
    for k in store:
        np.testing.assert_allclose(loaded[k]['vest'], store[k]['vest'])
        np.testing.assert_allclose(loaded[k]['boat'], store[k]['boat'])


def test_registry_banks_cache_invalidated_on_save(tmp_path):
    from athlete_attribution import AthleteAttribution
    attr = AthleteAttribution(_AttrHost(tmp_path))
    assert attr.registry_banks() == {}
    reg = {'Anna': {'vest': [np.ones(4) * 2], 'boat': [np.ones(18)]}}
    attr.save_registry(reg)
    banks = attr.registry_banks()
    assert list(banks) == ['Anna']
    np.testing.assert_allclose(np.linalg.norm(banks['Anna']['vest'][0]), 1.0)
    assert attr.registry_banks() is banks  # кеш между вызовами
    # новый реестр с диска (новая сессия) читает то же
    again = AthleteAttribution(_AttrHost(tmp_path))
    assert list(again.registry_banks()) == ['Anna']


def test_entry_zone_roundtrip_and_backward_compat(day_app, tmp_path):
    """Зона входа хранится в roi.entry_zone; без неё (старые файлы) - None."""
    write_cfg(tmp_path, {'roi': {'polygon': POLY}, 'roi_mode': 'polygon'})
    day_app.load_processing_config()
    assert day_app.entry_zone is None
    zone = [[20.0, 60.0], [80.0, 60.0], [80.0, 90.0], [20.0, 90.0]]
    day_app.entry_zone = zone
    day_app.save_processing_config()
    day_app.entry_zone = None
    day_app.load_processing_config()
    assert day_app.roi == POLY and day_app.entry_zone == zone
