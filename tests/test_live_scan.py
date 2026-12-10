"""Live-скан и разметки: номер разметки, дедуп кандидатов, candidates.yaml
туда-обратно, «выбрать все» сегментов по фильтру. Методы LiveScanMixin
вызываются на заглушке приложения без окна."""
import os
import threading
from types import SimpleNamespace

import pytest

import app as A
import i18n
import live_scan as L
from conftest import _Var


class FakeLiveApp(L.LiveScanMixin):
    get_relative_path = A.FreestyleParserApp.get_relative_path
    get_absolute_path = A.FreestyleParserApp.get_absolute_path
    _still_time = staticmethod(A.FreestyleParserApp._still_time)

    def __init__(self, folder):
        self.output_folder = str(folder)
        self.candidates_file = os.path.join(self.output_folder, 'candidates.yaml')
        self.candidates = []
        self.candidate_vars = {}
        self._candidates_lock = threading.RLock()
        self.athlete_segments = []
        self.selected_segments = set()
        self.processing = True
        self._active_slowmo_factor = 1
        self.need_update_attempts = False
        self.filter_var = _Var(i18n.tr('Все'))
        self.stills = []
        self.logs = []

    # --- заглушки приложения ---
    def log(self, msg, level=None):
        self.logs.append(str(msg))

    def _save_attempt_still(self, video_path, out_path, t_real, slowmo=1):
        self.stills.append((video_path, out_path, t_real))
        with open(out_path, 'wb') as f:
            f.write(b'jpg')
        return True


@pytest.fixture
def live(tmp_path):
    return FakeLiveApp(tmp_path)


def _attempt(src, start, end, thumb_t=None):
    return SimpleNamespace(source_video=src, start=start, end=end,
                           thumb_t=thumb_t)


@pytest.mark.parametrize('cand, expected', [
    ({'num': 7, 'thumbnail': '/x/cand_003.jpg'}, 7),
    ({'num': 0, 'thumbnail': '/x/cand_012.jpg'}, 12),   # старый candidates.yaml
    ({'thumbnail': None}, 0),
])
def test_candidate_num(live, cand, expected):
    assert live._candidate_num(cand) == expected


def test_on_candidate_found_skips_overlap(live):
    """Пересекающийся с уже найденным интервал того же файла - дубль."""
    live.on_candidate_found(_attempt('/v/a.MTS', 10.0, 20.0, thumb_t=12.0))
    live.on_candidate_found(_attempt('/v/a.MTS', 15.0, 25.0))   # дубль
    live.on_candidate_found(_attempt('/v/b.MTS', 15.0, 25.0))   # другой файл
    live.on_candidate_found(_attempt('/v/a.MTS', 20.0, 30.0))   # стык - не дубль
    assert [(c['file'], c['num']) for c in live.candidates] == \
        [('/v/a.MTS', 1), ('/v/b.MTS', 2), ('/v/a.MTS', 3)]
    # стоп-кадр - на thumb_t сканера, иначе на начале попытки
    assert [s[2] for s in live.stills] == [12.0, 15.0, 20.0]
    assert live.need_update_attempts


def test_candidates_yaml_roundtrip(live):
    live.on_candidate_found(_attempt(os.path.join(live.output_folder, 'a.MTS'),
                                     1.0, 5.0, thumb_t=2.0))
    live.on_candidate_found(_attempt(os.path.join(live.output_folder, 'b.MTS'),
                                     3.0, 9.0))
    live.candidates[1]['selected'] = False
    live.candidates[1]['status'] = 'cut'
    live.save_candidates()
    before = [dict(c) for c in live.candidates]
    live.load_candidates()
    assert live.candidates == before


def test_load_candidates_drops_missing_thumbs(live):
    live.on_candidate_found(_attempt('/v/a.MTS', 1.0, 5.0))
    live.on_candidate_found(_attempt('/v/a.MTS', 6.0, 9.0))
    live.save_candidates()
    os.remove(live.candidates[0]['thumbnail'])
    live.load_candidates()
    assert [c['num'] for c in live.candidates] == [2]


@pytest.mark.parametrize('filt, expected', [
    ('Все', {'k1', 'k2', 'k3'}),
    ('Неизвестно', {'k3'}),
    ('На подтверждение', {'k2', 'k3'}),
    ('Вася', {'k1'}),
])
def test_select_all_segments_by_filter(live, filt, expected):
    live.update_cut_button_state = lambda: None
    live.athlete_segments = [
        {'key': 'k1', 'athlete': 'Вася', 'confirmed': True},
        {'key': 'k2', 'athlete': 'Петя'},
        {'key': 'k3'},
        {'key': 'k4', 'athlete': 'Вася', 'cut_as': '0001.mp4'},  # уже нарезан
    ]
    live.filter_var = _Var(i18n.tr(filt) if filt != 'Вася' else filt)
    live._select_all_segments(True)
    assert live.selected_segments == expected
    live._select_all_segments(False)
    assert live.selected_segments == set()
