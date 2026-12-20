"""Движок групп для ленты «Атлеты дня» (линия 2.x), без UI.

Попытки дня группируются по похожести профилей (профиль по треку
главного атлета, track_profile.py), группе предлагается имя из
библиотеки/банков (athlete_library.AthleteLibrary.matching_banks) в два
уровня: 'auto' - можно присвоить молча, 'hint' - подсказка на одно
нажатие. Для потока «назвать группу» - ближайший уже названный атлет дня.

Пороги - замер на размеченных днях (2026-08-22, 165 попыток, 23 атлета,
и 4 малых дня; профили track/v1, лодка 0.15):
- автоприсвоение 0.88 / отрыв 0.03: 0 ошибок во всех режимах (внутри дня
  79-95% верно, между днями 50%), людей не из библиотеки не узнаёт;
- подсказка 0.85 / 0.01: на соревновании 87% верных подсказок, ~1% неверных;
- группы 0.89: 49 групп на 23 атлета, ~4 смешанных.

Чистый numpy (кластеризация без scipy), строк UI
нет. Профиль попытки: {'vest': вектор 1664 (HSV + OSNet), 'boat': 18 бинов}.
"""

import numpy as np

GROUP_THRESHOLD = 0.89   # average linkage: группы сливаются при похожести >= порога
# Ползунок «Группы: крупнее ... мельче» в лентах «Атлеты дня» / «Группы дня»:
# пороги группировки по делениям (уровень сохраняется на день, по умолчанию -
# 0.89). Пороги имён (AUTO/HINT) и цвет лодки от уровня не зависят.
GROUP_LEVELS = (0.80, 0.83, 0.86, 0.89, 0.92)
DEFAULT_GROUP_LEVEL = 3
AUTO_THRESHOLD = 0.88    # присвоить молча
AUTO_MARGIN = 0.03       # ... и отрыв от второго кандидата
HINT_THRESHOLD = 0.85    # подсказать (пользователь подтверждает)
HINT_MARGIN = 0.01
W_BOAT = 0.15            # вклад лодки в похожесть
# Цвет лодки «без воды» (track_profile.boat_signature, профиль 'boat2') -
# только для групп дня: у обеих попыток цвет надёжен и различается -
# штраф, совпадает - бонус. Замер (22.08 / 25.08, порог групп 0.89):
# действий 72 -> 63 / 47 -> 45, попыток в чужих группах не больше.
# Подсказки имён его не используют.
BOAT2_REL = 0.6          # надёжность: min(1, 2 * доля чистых пикселей) * пик ±1 бин
BOAT2_DMAX = 2           # «тот же цвет»: hue в пределах ±2 бинов из 36
BOAT2_PENALTY = 0.2
BOAT2_BONUS = 0.05

LEVEL_AUTO, LEVEL_HINT, LEVEL_NONE = 'auto', 'hint', 'none'

# Сравниваются только профили одной версии: образцы библиотеки - профили
# по треку (track_profile.PROFILE_VERSION); старые зонные профили той же
# размерности (без версии) с ними несравнимы.
PROFILE_VERSION = 'track/v1'


def comparable(profiles, version=PROFILE_VERSION):
    """Профили нужной версии: {ключ: профиль} без старых/чужих."""
    return {k: p for k, p in (profiles or {}).items()
            if p is not None and p.get('version') == version}


# === Похожесть ===

def _prep(vests, boats):
    """-> (V L2-нормированные строки, B нормированные по сумме, топ-бин,
    есть ли лодка)."""
    V = np.asarray(vests, dtype=float).reshape(len(vests), -1)
    V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
    B = np.asarray(boats, dtype=float).reshape(len(boats), -1)
    sums = B.sum(axis=1)
    has = sums > 0
    top = np.argmax(B, axis=1)
    return V, top, has


def _sim(Pa, Pb, w_boat):
    """Похожесть каждой строки a с каждой строкой b (a - «попытка», b -
    «образец банка»):
    (1 - w) * cos(OSNet+жилет) + w * [лодка того же цвета ±1 бин];
    у попытки без лодки - только косинус."""
    Va, ta, ha = Pa
    Vb, tb, _ = Pb
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        R = Va @ Vb.T
    d = np.abs(ta[:, None] - tb[None, :])
    d = np.minimum(d, 18 - d)
    M = (d <= 1).astype(float)
    w_reid = 1.0 - w_boat
    S = np.where(ha[:, None], w_reid * R + w_boat * M, R * w_reid / (w_reid + w_boat))
    return S


def sim_matrix(profiles, names, w_boat=W_BOAT):
    """Симметричная матрица похожести попыток (среднее двух направлений:
    у попытки без лодки похожесть считается только по косинусу)."""
    P = _prep([profiles[n]['vest'] for n in names], [profiles[n]['boat'] for n in names])
    S = _sim(P, P, w_boat)
    S = (S + S.T) / 2.0
    np.fill_diagonal(S, 1.0)
    return S


def boat2_color(profile):
    """-> (бин hue 0..35, надёжность 0..1) цвета лодки без воды или None."""
    b = (profile or {}).get('boat2')
    if b is None:
        return None
    b = np.asarray(b, dtype=float)
    hist, kf = b[:-1], float(b[-1])
    n = len(hist)
    if n == 0 or hist.sum() <= 0:
        return None
    hist = hist / hist.sum()
    t = int(np.argmax(hist))
    peak = hist[t] + hist[(t - 1) % n] + hist[(t + 1) % n]
    return t, min(1.0, 2.0 * kf) * float(peak)


def boat2_adjust(profiles, names):
    """Поправка к матрице похожести за цвет лодки (только надёжный у обеих)."""
    cols = [boat2_color(profiles[n]) for n in names]
    A = np.zeros((len(names), len(names)))
    idx = [i for i, c in enumerate(cols) if c is not None and c[1] >= BOAT2_REL]
    for a in idx:
        for b in idx:
            if a == b:
                continue
            d = abs(cols[a][0] - cols[b][0])
            d = min(d, 36 - d)
            A[a, b] = -BOAT2_PENALTY if d > BOAT2_DMAX else BOAT2_BONUS
    return A


# === Группы ===

def clamp_group_level(level):
    """Уровень ползунка 0..len(GROUP_LEVELS)-1; мусор - по умолчанию."""
    try:
        level = int(level)
    except (TypeError, ValueError):
        return DEFAULT_GROUP_LEVEL
    return min(max(level, 0), len(GROUP_LEVELS) - 1)


def level_threshold(level):
    """Порог группировки для уровня ползунка."""
    return GROUP_LEVELS[clamp_group_level(level)]


def _average_linkage(S, threshold, labels=None):
    """Иерархическая кластеризация average linkage (UPGMA) по матрице
    похожести: сливаем пару кластеров с наибольшей средней похожестью,
    пока она >= threshold. То же, что scipy linkage('average') + fcluster
    по расстоянию 1 - threshold, но без scipy (в CI его нет).
    labels - по элементу: метка или None; кластеры с разными метками не
    сливаются ни при каком пороге (cannot-link: разные подтверждённые
    атлеты, «✗ не он»). Метки кластера только копятся, поэтому запрет,
    раз возникнув, остаётся.
    -> список кластеров (списки индексов по возрастанию)."""
    n = len(S)
    sim = np.array(S, dtype=float)
    np.fill_diagonal(sim, -np.inf)
    marks = [set() if lab is None else {lab} for lab in (labels or [None] * n)]

    def forbid(i):
        if not marks[i]:
            return
        for k in range(n):
            if k != i and active[k] and marks[k] and marks[k] != marks[i]:
                sim[i, k] = sim[k, i] = -np.inf

    size = np.ones(n)
    clusters = {i: [i] for i in range(n)}
    active = np.ones(n, dtype=bool)
    for i in range(n):
        forbid(i)
    while active.sum() > 1:
        masked = np.where(active[:, None] & active[None, :], sim, -np.inf)
        i, j = np.unravel_index(int(np.argmax(masked)), masked.shape)
        if masked[i, j] < threshold:
            break
        i, j = min(i, j), max(i, j)
        # средняя похожесть нового кластера с остальными - взвешенная по размерам
        with np.errstate(invalid='ignore'):
            row = (sim[i] * size[i] + sim[j] * size[j]) / (size[i] + size[j])
        sim[i, :] = row
        sim[:, i] = row
        sim[i, i] = -np.inf
        marks[i] |= marks[j]
        active[j] = False
        sim[j, :] = -np.inf
        sim[:, j] = -np.inf
        size[i] += size[j]
        clusters[i] = sorted(clusters[i] + clusters.pop(j))
        forbid(i)
    return [clusters[k] for k in sorted(clusters)]


def group_attempts(profiles, threshold=GROUP_THRESHOLD, w_boat=W_BOAT, labels=None):
    """Группы попыток дня. profiles: {имя попытки: {'vest', 'boat'}}.
    Average linkage по похожести попытка-попытка; группы сливаются, пока
    средняя похожесть между ними >= threshold. labels - {имя попытки:
    метка} (подтверждённый атлет, своя метка у «✗ не он»): группы с
    разными метками не сливаются никогда. Порядок детерминирован:
    группы по убыванию размера, затем по первой попытке.
    -> [{'members': [имена по порядку], 'representative': имя попытки,
    ближайшей к центру группы (для превью), 'cohesion': средняя похожесть
    внутри группы}]"""
    names = sorted(profiles)
    if not names:
        return []
    if len(names) == 1:
        return [{'members': names, 'representative': names[0], 'cohesion': 1.0}]
    S = sim_matrix(profiles, names, w_boat)
    lab = [labels.get(n) for n in names] if labels else None
    idx = _average_linkage(S + boat2_adjust(profiles, names), threshold, lab)
    groups = []
    for members in idx:
        sub = S[np.ix_(members, members)]
        if len(members) > 1:
            mean_to_others = (sub.sum(axis=1) - 1.0) / (len(members) - 1)
            rep = members[int(np.argmax(mean_to_others))]
            cohesion = float((sub.sum() - len(members)) / (len(members) * (len(members) - 1)))
        else:
            rep, cohesion = members[0], 1.0
        groups.append({'members': [names[i] for i in members],
                       'representative': names[rep],
                       'cohesion': round(cohesion, 4)})
    groups.sort(key=lambda g: (-len(g['members']), g['members'][0]))
    return groups


# === Имя группы из библиотеки / банков ===

def _group_scores(group, profiles, banks, w_boat):
    """{ключ банка: похожесть группы} - среднее по попыткам группы от
    похожести попытки на банк (max по образцам банка)."""
    members = group['members']
    P = _prep([profiles[n]['vest'] for n in members], [profiles[n]['boat'] for n in members])
    scores = {}
    for key, b in banks.items():
        vests = b['vest'] if isinstance(b['vest'], list) else [b['vest']]
        boats = b['boat'] if isinstance(b['boat'], list) else [b['boat']]
        if not len(vests):
            continue
        S = _sim(P, _prep(vests, boats), w_boat)
        scores[key] = float(S.max(axis=1).mean())
    return scores


def _level(best, second):
    if best >= AUTO_THRESHOLD and best - second >= AUTO_MARGIN:
        return LEVEL_AUTO
    if best >= HINT_THRESHOLD and best - second >= HINT_MARGIN:
        return LEVEL_HINT
    return LEVEL_NONE


def suggest_names(groups, profiles, banks, roster=None, w_boat=W_BOAT):
    """Кандидат в имена для каждой группы.

    banks: {ключ: {'name', 'vest': [...], 'boat': [...]}} -
    AthleteLibrary.matching_banks(). roster - ключи атлетов, бывших на
    тренировке (None - все): кандидаты только из состава; если группа
    сильно (>= AUTO_THRESHOLD) похожа на кого-то вне состава сильнее,
    чем на лучшего из состава, - not_in_roster = его ключ (возможно,
    состав неполный).
    -> список (по порядку groups) {'athlete', 'score', 'second',
    'second_score', 'level': 'auto'|'hint'|'none', 'not_in_roster'}."""
    out = []
    roster = set(roster) if roster is not None else None
    for g in groups:
        scores = _group_scores(g, profiles, banks, w_boat)
        allowed = {k: s for k, s in scores.items() if roster is None or k in roster}
        ranked = sorted(allowed.items(), key=lambda kv: (-kv[1], kv[0]))
        best, best_s = ranked[0] if ranked else (None, 0.0)
        second, second_s = ranked[1] if len(ranked) > 1 else (None, 0.0)
        level = _level(best_s, second_s) if best is not None else LEVEL_NONE
        outside = None
        if roster is not None:
            ext = sorted(((s, k) for k, s in scores.items() if k not in roster), reverse=True)
            if ext and ext[0][0] >= AUTO_THRESHOLD and ext[0][0] > best_s:
                outside = ext[0][1]
        out.append({'athlete': best if level != LEVEL_NONE else None,
                    'candidate': best,
                    'score': round(best_s, 4),
                    'second': second, 'second_score': round(second_s, 4),
                    'level': level, 'not_in_roster': outside})
    return out


def next_group_hint(named_groups, group, profiles, w_boat=W_BOAT):
    """Подсказка для потока «назвать группу»: уже названный атлет дня,
    ближайший к группе (max похожести между попытками группы и
    попытками атлета). named_groups: {атлет: [имена попыток]}.
    -> (атлет, похожесть) или None."""
    best = None
    members = group['members'] if isinstance(group, dict) else list(group)
    if not members:
        return None
    P = _prep([profiles[n]['vest'] for n in members], [profiles[n]['boat'] for n in members])
    for athlete in sorted(named_groups):
        att = [n for n in named_groups[athlete] if n in profiles]
        if not att:
            continue
        Q = _prep([profiles[n]['vest'] for n in att], [profiles[n]['boat'] for n in att])
        S = (_sim(P, Q, w_boat) + _sim(Q, P, w_boat).T) / 2.0
        s = float(S.max())
        if best is None or s > best[1]:
            best = (athlete, s)
    return (best[0], round(best[1], 4)) if best else None
