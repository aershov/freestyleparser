"""Атлеты на плитках нарезанных попыток дня (линия 2.x), без tkinter и
строк UI: ярлык плитки, фильтры сетки, раскладка подсказок «Определить
атлетов», кандидаты для меню имени.

Привязки - athletes.yaml дня (day_athletes): confirmed - подтверждено
пользователем; suggested - подсказка движка с уровнем 'auto'
(0.88 / отрыв 0.03) или 'hint' (0.85 / 0.01). Атлеты - по uuid
библиотеки (объединённые - через AthleteLibrary.canonical).
"""

import athlete_groups as ag
import day_athletes as da

CONFIRMED = da.CONFIRMED
SUGGESTED = da.SUGGESTED

# ярлыки плитки
LABEL_CONFIRMED, LABEL_AUTO, LABEL_HINT, LABEL_NONE = 'confirmed', 'auto', 'hint', 'none'

# фильтры сетки
F_ALL, F_NONE, F_REVIEW, F_ATHLETE = 'all', 'none', 'review', 'athlete'


def entry(day_attempts, name, canonical=None):
    """Привязка попытки с актуальным uuid; None - нет привязки или атлет
    забыт."""
    a = (day_attempts or {}).get(name)
    if not a or not a.get('athlete'):
        return None
    aid = canonical(a['athlete']) if canonical else a['athlete']
    if aid is None:
        return None
    return dict(a, athlete=aid)


def tile_label(day_attempts, name, canonical=None):
    """-> (ярлык, uuid атлета | None)."""
    a = entry(day_attempts, name, canonical)
    if a is None:
        return LABEL_NONE, None
    if a.get('status') == CONFIRMED:
        return LABEL_CONFIRMED, a['athlete']
    return (LABEL_HINT if a.get('level') == LABEL_HINT else LABEL_AUTO), a['athlete']


def filter_counts(names, day_attempts, canonical=None):
    """Числа для фильтров: {'all', 'none', 'review', 'athletes': {uuid: n}}
    (у атлета - подтверждённые и предложенные)."""
    out = {F_ALL: len(names), F_NONE: 0, F_REVIEW: 0, 'athletes': {}}
    for n in names:
        a = entry(day_attempts, n, canonical)
        if a is None:
            out[F_NONE] += 1
            continue
        if a.get('status') == SUGGESTED:
            out[F_REVIEW] += 1
        out['athletes'][a['athlete']] = out['athletes'].get(a['athlete'], 0) + 1
    return out


def filter_attempts(names, day_attempts, flt, canonical=None):
    """Попытки (имена клипов) под фильтром flt: (F_ALL,), (F_NONE,),
    (F_REVIEW,) или (F_ATHLETE, uuid)."""
    kind = flt[0] if flt else F_ALL
    if kind == F_ALL:
        return list(names)
    out = []
    for n in names:
        a = entry(day_attempts, n, canonical)
        if kind == F_NONE:
            ok = a is None
        elif kind == F_REVIEW:
            ok = a is not None and a.get('status') == SUGGESTED
        else:
            ok = a is not None and a['athlete'] == flt[1]
        if ok:
            out.append(n)
    return out


def attempt_candidates(profile, banks, limit=5, w_boat=ag.W_BOAT):
    """Кандидаты для одной попытки: [(ключ банка, похожесть)] по убыванию
    (профиль старой версии с банками не сравнивается - пусто)."""
    if profile is None or not banks or profile.get('version') != ag.PROFILE_VERSION:
        return []
    scores = ag._group_scores({'members': ['x']}, {'x': profile}, banks, w_boat)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]


def day_roster(day_data, canonical=None, extra=()):
    """Состав дня: атлеты с подтверждёнными попытками/разметками в
    athletes.yaml дня + extra (отмеченные карточки ленты)."""
    roster = set()
    for a in (day_data.get('attempts') or {}).values():
        if a and a.get('status') == CONFIRMED and a.get('athlete'):
            aid = canonical(a['athlete']) if canonical else a['athlete']
            if aid:
                roster.add(aid)
    roster.update(x for x in extra if x)
    return roster


def suggest_for(profile, banks, roster, w_boat=ag.W_BOAT):
    """Подсказка одной попытке с учётом состава дня.

    Внутри дня большинство людей может не быть в библиотеке, и их уверенно
    путает с похожими известными (замер 2026-08-22), поэтому:
    - состава нет - любое совпадение только подсказка (на проверку);
    - автоярлык - только атлету из состава, и если вне состава нет
      совпадения сильнее;
    - совпадение вне состава - подсказка («возможно, это X»).
    -> (ключ атлета | None, похожесть, уровень)."""
    one = ([{'members': ['x']}], {'x': profile})
    free = ag.suggest_names(*one, banks, w_boat=w_boat)[0]
    if not roster:
        if free['level'] == ag.LEVEL_NONE:
            return None, free['score'], ag.LEVEL_NONE
        return free['athlete'], free['score'], ag.LEVEL_HINT
    s = ag.suggest_names(*one, banks, roster=roster, w_boat=w_boat)[0]
    outside = free['level'] != ag.LEVEL_NONE and free['athlete'] not in roster \
        and free['score'] > s['score']
    if s['level'] == ag.LEVEL_AUTO and not outside and s['not_in_roster'] is None:
        return s['athlete'], s['score'], ag.LEVEL_AUTO
    if outside:
        return free['athlete'], free['score'], ag.LEVEL_HINT
    if s['level'] != ag.LEVEL_NONE:
        return s['athlete'], s['score'], ag.LEVEL_HINT
    return None, s['score'], ag.LEVEL_NONE


def apply_suggestions(day_data, profiles, banks, names, canonical=None,
                      w_boat=ag.W_BOAT, roster=None):
    """Раскладка подсказок по попыткам names с профилем текущей версии
    (suggest_for): auto -> suggested level auto, hint -> suggested level
    hint, иначе прежняя подсказка снимается. Подтверждённые не трогаются.
    Ключи банков - локальные uuid (атлеты банков без локального -
    пропускаются: подсказка должна указывать на атлета библиотеки).
    roster - состав дня (None - day_roster(day_data)).
    -> {'auto': n, 'hint': n, 'none': n, 'confirmed': n}."""
    counts = {LABEL_AUTO: 0, LABEL_HINT: 0, LABEL_NONE: 0, LABEL_CONFIRMED: 0}
    local = {k: v for k, v in banks.items() if ':' not in str(k)}
    profiles = ag.comparable(profiles)
    if roster is None:
        roster = day_roster(day_data, canonical)
    for n in names:
        cur = entry(day_data['attempts'], n, canonical)
        if cur is not None and cur.get('status') == CONFIRMED:
            counts[LABEL_CONFIRMED] += 1
            continue
        p = profiles.get(n)
        if p is None:
            continue
        aid, score, level = suggest_for(p, local, roster, w_boat)
        if level == ag.LEVEL_NONE:
            day_data['attempts'].pop(n, None)
            counts[LABEL_NONE] += 1
            continue
        da.set_attempt(day_data, n, aid, SUGGESTED, sim=score, level=level)
        counts[level] += 1
    return counts


def canonicalize_day(day_data, canonical):
    """Привязки дня на объединённых атлетов -> актуальный uuid
    (забытые - убираются). -> True, если что-то поменялось."""
    changed = False
    for n, a in list(day_data['attempts'].items()):
        if not a or not a.get('athlete'):
            continue
        aid = canonical(a['athlete'])
        if aid is None:
            del day_data['attempts'][n]
            changed = True
        elif aid != a['athlete']:
            a['athlete'] = aid
            changed = True
    return changed


def drop_athlete(day_data, athlete_id):
    """Убирает из дня все привязки к атлету. -> сколько убрано."""
    names = [n for n, a in day_data['attempts'].items()
             if a and a.get('athlete') == athlete_id]
    for n in names:
        del day_data['attempts'][n]
    return len(names)


def needs_profile(profiles, names, version):
    """Попытки без профиля нужной версии (их считает «Определить атлетов»)."""
    return [n for n in names
            if n not in profiles or profiles[n].get('version') != version]


def seed_samples(library, day_data, day_tag, profiles, names, version, canonical=None):
    """Образцы библиотеки из подтверждённых попыток дня с профилем нужной
    версии (source «день/клип»; повторный вызов не дублирует).
    -> сколько образцов записано."""
    import ribbon_model as rm
    n_added = 0
    for n in names:
        a = entry(day_data['attempts'], n, canonical)
        p = profiles.get(n)
        if a is None or a.get('status') != CONFIRMED or p is None \
                or p.get('version') != version:
            continue
        src = rm.sample_source(day_tag, n)
        library.remove_samples(a['athlete'], [src])
        if library.add_sample(a['athlete'], p['vest'], p['boat'], source=src):
            n_added += 1
    return n_added


def library_rows(library):
    """Строки окна «Атлеты…»: [(uuid, имя, это я, образцов, последний раз
    виден)] по имени."""
    rows = []
    for aid, a in library.athletes().items():
        rows.append((aid, a.get('name') or '', bool(a.get('is_me')),
                     library.sample_count(aid), a.get('last_seen') or ''))
    return sorted(rows, key=lambda r: (r[1].casefold(), r[0]))


def merge_order(rows_by_id, a, b):
    """Кто остаётся при объединении: больше образцов, при равенстве -
    «это я», затем первый выбранный. -> (keep, other)."""
    ra, rb = rows_by_id[a], rows_by_id[b]
    if (rb[3], rb[2]) > (ra[3], ra[2]):
        return b, a
    return a, b
