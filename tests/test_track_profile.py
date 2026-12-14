"""Профиль попытки по треку главного атлета: выбор главного трека,
ROI, накопление по трекам (на заглушках YOLO/OSNet, без torch) и
profile_version в attempt_profiles.npz."""
import sys
import types

import numpy as np
import pytest

import track_profile as tp

# ROI 2026-08-22 (проценты): бочка внизу кадра, улово сверху - вне ROI
ROI = [(5.3, 97.1), (8.3, 53.3), (12.3, 43.3), (62.5, 36.3), (99.3, 56.7), (97.6, 97.9)]


def box(cx, cy, w=0.08, h=0.12):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def obs(t0, t1, cx, cy, step=0.5):
    return [(t, box(cx, cy)) for t in np.arange(t0, t1 + 1e-9, step)]


# === select_main_track ===

def test_main_is_most_time_in_roi():
    tracks = {1: obs(0, 15, 0.6, 0.7), 2: obs(3, 8, 0.6, 0.7)}
    assert tp.select_main_track(tracks, 15.0, ROI) == 1


def test_outside_roi_not_counted():
    # ждущий в улове (вне ROI) весь клип против атлета в бочке половину
    tracks = {1: obs(0, 20, 0.45, 0.3), 2: obs(4, 12, 0.6, 0.75)}
    assert tp.select_main_track(tracks, 20.0, ROI) == 2


def test_late_entry_does_not_win():
    # 0257: следующий атлет заходит в последние секунды, наблюдений у него
    # много (близко к центру), у основного - меньше и у края
    main = obs(0, 10, 0.25, 0.8, step=1.0)
    late = obs(10.5, 12, 0.55, 0.7, step=0.1)
    assert tp.select_main_track({1: main, 2: late}, 12.0, ROI) == 1


def test_early_tail_does_not_win():
    prev = obs(0, 1.9, 0.55, 0.7, step=0.05)
    main = obs(2.5, 12, 0.3, 0.85, step=1.0)
    assert tp.select_main_track({1: prev, 2: main}, 14.0, ROI) == 2


def test_closer_to_roi_center_wins_on_equal_time():
    edge = obs(2, 10, 0.12, 0.9)
    center = obs(2, 10, 0.55, 0.7)
    assert tp.select_main_track({1: edge, 2: center}, 12.0, ROI) == 2


def test_short_clip_falls_back_to_all_samples():
    tracks = {1: obs(0, 1.5, 0.55, 0.7), 2: obs(0, 0.5, 0.55, 0.7)}
    assert tp.select_main_track(tracks, 3.0, ROI) == 1


def test_no_tracks_or_all_outside():
    assert tp.select_main_track({}, 10.0, ROI) is None
    assert tp.select_main_track({1: obs(0, 10, 0.4, 0.2)}, 10.0, ROI) is None


def test_rect_roi_and_no_roi():
    tracks = {1: obs(2, 10, 0.1, 0.1), 2: obs(2, 4, 0.5, 0.5)}
    assert tp.select_main_track(tracks, 12.0, (30, 30, 70, 70)) == 2
    assert tp.select_main_track(tracks, 12.0, None) == 1


def test_roi_helpers():
    assert tp.roi_is_rect((10, 10, 90, 90))
    assert not tp.roi_is_rect([(1, 2), (3, 4), (5, 6), (7, 8)])
    inside, d = tp.roi_center_dist(box(0.5, 0.5), tp.roi_polygon((0, 0, 100, 100)))
    assert inside and d == pytest.approx(0.0)
    inside, _ = tp.roi_center_dist(box(0.45, 0.2), ROI)
    assert not inside


# === TrackZoneProfiler на заглушках ===

class _Bank:
    def __init__(self):
        self.items = []

    def add(self, v, q):
        if v is not None:
            self.items.append(np.asarray(v, dtype=float))

    def mean(self):
        if not self.items:
            return None
        m = np.mean(self.items, axis=0)
        return m / max(np.linalg.norm(m), 1e-9)


class _Embedder:
    def embed(self, crop):
        return crop.reshape(-1, 3).mean(axis=0) + 1.0


@pytest.fixture
def fake_av2(monkeypatch):
    m = types.SimpleNamespace(
        Bank=_Bank, BOAT_MIN_FRAC=0.3, VEST_DIM=3,
        hsv_hist=lambda c, mask=None: c.reshape(-1, 3).mean(axis=0) + 1.0,
        hue_bins=lambda c: None)
    monkeypatch.setitem(sys.modules, 'attempts_v2', m)
    return m


class _T:
    def __init__(self, v):
        self.v = np.asarray(v, dtype=float)

    def cpu(self):
        return self

    def numpy(self):
        return self.v

    def __getitem__(self, i):
        return self.v[i] if self.v.ndim == 1 else _T(self.v[i])

    def __float__(self):
        return float(self.v)

    def __int__(self):
        return int(self.v)


class _Box:
    def __init__(self, xyxy, conf=0.9, cls=0):
        self.xyxy = _T([xyxy])
        self.conf = [conf]
        self.cls = [cls]


class _Res:
    def __init__(self, boxes):
        self.boxes = boxes


def _frame(people):
    """Кадр 600x340 с прямоугольниками-«людьми» своего цвета."""
    f = np.zeros((340, 600, 3), np.uint8)
    for (x1, y1, x2, y2), color in people:
        f[int(y1):int(y2), int(x1):int(x2)] = color
    return f


def test_profiler_uses_main_athlete_only(fake_av2):
    red, blue = (0, 0, 200), (200, 0, 0)
    prof = tp.TrackZoneProfiler(100.0, ROI, embedder=_Embedder(),
                                model_names={0: 'person'}, rate=2.0)
    for k in range(30):                      # 15 с зоны, 2 сэмпла/с
        t = 100.0 + k * 0.5
        dx = 6 * ((k * 7) % 5 - 2)           # атлет «болтается» в бочке
        athlete = (300 + dx, 220, 360 + dx, 300)
        waiting = (260, 80, 285, 110)        # улово сверху - вне ROI
        people = [(athlete, red), (waiting, blue)]
        res = [_Res([_Box(b) for b, _ in people])]
        prof.on_sample(t, _frame(people), res)
    r = prof.result(100.0, 115.0)
    assert r['profile_version'] == tp.PROFILE_VERSION
    # профиль - красного атлета, синий из улова не подмешан
    expect = np.array(red, float) + 1.0
    assert r['reid'] == pytest.approx(expect / np.linalg.norm(expect))
    assert r['vest'] == pytest.approx(expect / np.linalg.norm(expect))
    assert 100.0 <= r['thumb_t'] <= 115.0
    full = tp.full_vector(r)
    assert np.linalg.norm(full) == pytest.approx(1.0)


def test_profiler_empty_zone(fake_av2):
    prof = tp.TrackZoneProfiler(0.0, ROI, embedder=_Embedder(),
                                model_names={0: 'person'}, rate=2.0)
    prof.on_sample(0.0, _frame([]), [_Res([])])
    r = prof.result(0.0, 5.0)
    assert r['reid'] is None and r['vest'] is None
    assert tp.full_vector(r) is None


# === profile_version в профилях дня ===

class _App:
    def __init__(self, folder):
        self.output_folder = str(folder)
        self._app_folder = str(folder)

    def log(self, *a, **k):
        pass


def test_profile_store_version_roundtrip(tmp_path):
    from athlete_attribution import AthleteAttribution
    aa = AthleteAttribution(_App(tmp_path))
    v = np.ones(1664) / np.sqrt(1664)
    aa.save_profile_store({'a.mp4': {'vest': v, 'boat': np.zeros(18), 'version': 'track/v1'},
                           'b.mp4': {'vest': v, 'boat': np.zeros(18)}})
    st = aa.load_profile_store()
    assert st['a.mp4']['version'] == 'track/v1'
    assert 'version' not in st['b.mp4']


def test_old_profile_store_has_no_version(tmp_path):
    from athlete_attribution import AthleteAttribution
    np.savez(str(tmp_path / 'attempt_profiles.npz'), names=np.array(['a.mp4']),
             vest=np.zeros((1, 1664)), boat=np.zeros((1, 18)))
    st = AthleteAttribution(_App(tmp_path)).load_profile_store()
    assert 'version' not in st['a.mp4']


def test_weights():
    import athlete_groups as ag
    assert ag.W_BOAT == 0.15


def test_boat_signature_ignores_water():
    """Красная лодка на синей воде с белой пеной: цвет - красный, вода и
    пена в рамке лодки не считаются."""
    import cv2
    frame = np.zeros((200, 300, 3), np.uint8)
    frame[:] = (200, 120, 40)                       # синяя вода (BGR)
    frame[150:200, :] = (240, 240, 240)              # пена
    cv2.rectangle(frame, (110, 90), (190, 120), (20, 20, 220), -1)   # красная лодка
    sig = tp.boat_signature(frame, (100, 80, 200, 130))
    assert sig is not None
    hist, kf = sig
    top = int(np.argmax(hist))
    assert top in (0, 1, tp.BOAT2_BINS - 1) and hist[top] > 0.8
    assert 0.3 < kf < 0.7        # вода в рамке лодки отброшена
    assert tp.boat_signature(frame, (0, 0, 2, 2)) is None
