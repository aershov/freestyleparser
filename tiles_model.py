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


def apply_suggestions(day_data, profiles, banks, names, canonical=None,
                      w_boat=ag.W_BOAT, threshold=ag.GROUP_THRESHOLD):
    """Подсказки попыткам names по группам дня.

    Внутри дня большинства людей может не быть в библиотеке, и по одной
    попытке их уверенно путает с похожими известными (замер 2026-08-22),
    поэтому попытки дня группируются (group_attempts, threshold), и:
    - группа с подтверждёнными попытками одного атлета X («привязана»):
      авто X, если попытка и сама ближе всего к X (>= HINT), иначе «X?»;
    - группа с подтверждёнными разными атлетами (смешанная): каждой
      попытке - «Имя?» её лучшего кандидата (>= HINT), на проверку;
    - группа без подтверждённых: «Имя?» лучшего кандидата группы, если
      средняя похожесть группы на него >= HINT, иначе без подсказки.
    Подтверждённые не трогаются; отделённые пользователем (day_data
    ['separate'], «Отделить» в «На проверку») - без подсказки и вне групп;
    сравниваются только профили текущей версии; ключи банков - локальные
    uuid.
    -> {'auto', 'hint', 'none', 'confirmed', 'new_groups'} - new_groups:
    групп без подтверждённых и без кандидата (новые люди - назвать)."""
    counts = {LABEL_AUTO: 0, LABEL_HINT: 0, LABEL_NONE: 0, LABEL_CONFIRMED: 0,
              'new_groups': 0}
    local = {k: v for k, v in banks.items() if ':' not in str(k)}
    profiles = ag.comparable(profiles)
    day = day_data['attempts']
    apart = set(day_data.get('separate') or ())
    confirmed = {}
    for n in names:
        cur = entry(day, n, canonical)
        if cur is not None and cur.get('status') == CONFIRMED:
            confirmed[n] = cur['athlete']
            counts[LABEL_CONFIRMED] += 1
        elif n in apart:
            if cur is not None:
                day.pop(n, None)
            counts[LABEL_NONE] += 1
    sub = {n: profiles[n] for n in names if n in profiles
           and not (n in apart and n not in confirmed)}
    groups = ag.group_attempts(sub, threshold, w_boat) if sub else []

    def best(members):
        s = ag.suggest_names([{'members': members}], sub, local, w_boat=w_boat)[0]
        if s['candidate'] is not None and s['score'] >= ag.HINT_THRESHOLD:
            return s['candidate'], s['score']
        return None, s['score']

    def put(n, aid, score, level):
        if level == ag.LEVEL_NONE:
            day.pop(n, None)
        else:
            da.set_attempt(day_data, n, aid, SUGGESTED, sim=score, level=level)
        counts[level] += 1

    for g in groups:
        bound = {confirmed[m] for m in g['members'] if m in confirmed}
        free = [m for m in g['members'] if m not in confirmed]
        if not free:
            continue
        if len(bound) == 1:
            x = next(iter(bound))
            for m in free:
                cand, score = best([m])
                if x not in local or cand == x:
                    put(m, x, score, ag.LEVEL_AUTO)
                else:
                    put(m, x, round(ag._group_scores({'members': [m]}, sub, local,
                                                     w_boat).get(x, 0.0), 4), ag.LEVEL_HINT)
        elif bound:
            for m in free:
                cand, score = best([m])
                put(m, cand, score, ag.LEVEL_HINT if cand else ag.LEVEL_NONE)
        else:
            cand, score = best(free)
            for m in free:
                put(m, cand, score, ag.LEVEL_HINT if cand else ag.LEVEL_NONE)
            if cand is None:
                counts['new_groups'] += 1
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


def needs_boat2(profiles, names, version):
    """Попытки с профилем нужной версии, но без цвета лодки «без воды»
    (профиль посчитан до boat2) - досчитать только цвет."""
    import track_profile
    return [n for n in names if n in profiles
            and profiles[n].get('version') == version
            and not track_profile.has_boat2(profiles[n])]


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
