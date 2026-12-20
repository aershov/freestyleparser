"""Модель ленты «Атлеты дня» (режим «Сканирование попыток», линия 2.x):
карточки атлетов/групп над разметками скана, без tkinter и строк UI.

Разметки (кандидаты скана) с профилем атлета (candidate_profiles.npz):
- подтверждённые (athletes.yaml дня, ключ разметки «исходник@начало») -
  одна карточка на атлета библиотеки (две группы с одним именем = одна
  карточка);
- остальные группируются athlete_groups.group_attempts, каждой группе -
  имя из библиотеки/банков (suggest_names: auto/hint/none), подсказка
  «как у группы X» (next_group_hint) и список кандидатов для меню.
Состав тренировки = имена карточек с включённым чекбоксом
(подтверждённые и узнанные auto): пока ни одна карточка с именем не
отмечена, кандидаты - вся библиотека.

При нарезке подтверждение переносится с ключа разметки на имя клипа
(transfer_cut).
"""

import os

import numpy as np

import athlete_groups as ag
import day_athletes as da

CONFIRMED = 'confirmed'
MAX_MENU_CANDIDATES = 5
# выброс группы: средняя похожесть на остальных её попыток ниже порога
# (обычно своя попытка похожа на своих на 0.75-0.90, чужая - на ~0.5)
OUTLIER_SIM = 0.6
OUTLIER_MIN_SIZE = 3       # в группе из 2 не понять, кто из двоих лишний


def cand_key(file, start):
    """Ключ разметки: имя исходника + начало (как
    AthleteAttribution.candidate_profile_key)."""
    return f"{os.path.basename(str(file))}@{float(start):.2f}"


def is_cand_key(key):
    return '@' in str(key)


# === Карточки ===

def _representative(profiles, members, w_boat=ag.W_BOAT):
    if len(members) == 1:
        return members[0]
    S = ag.sim_matrix(profiles, members, w_boat)
    return members[int(np.argmax(S.sum(axis=1)))]


def _bank_name(banks, names, key):
    if key in names:
        return names[key]
    b = banks.get(key)
    return b.get('name') if b else str(key)


def build_cards(keys, profiles, day_attempts, banks, names=None, selected=None,
                threshold=ag.GROUP_THRESHOLD, w_boat=ag.W_BOAT, separate=None):
    """Карточки ленты.

    keys - ключи разметок (по порядку сетки); profiles - {ключ: профиль}
    (разметки без профиля в ленту не попадают); day_attempts -
    athletes.yaml['attempts']; banks - AthleteLibrary.matching_banks();
    names - {uuid: имя} локальных атлетов; selected - ключи отмеченных
    разметок (для состава; None - состав не ограничен); separate - ключи,
    которые пользователь убрал из группы («✗ не он»): каждый - своя
    карточка, в группы не сливается; threshold - порог групп (ползунок
    детализации, athlete_groups.GROUP_LEVELS). Подтверждённые в группировке
    не участвуют (карточка на атлета), поэтому при любом пороге разные
    подтверждённые атлеты не склеиваются, а имена и ✓/✗ не теряются.
    -> [{'id', 'members', 'representative', 'athlete', 'level'
    ('confirmed'|'auto'|'hint'|'none'), 'name', 'number' (для «Атлет N»),
    'score', 'candidates': [(ключ, имя, похожесть)], 'similar_to':
    (uuid, имя, похожесть) | None, 'maybe': (ключ, имя) | None}]."""
    names = dict(names or {})
    profiles = ag.comparable(profiles)   # старые профили с банками не сравниваются
    keys = [k for k in keys if k in profiles]
    confirmed = {}
    rest = []
    for k in keys:
        a = (day_attempts or {}).get(k) or {}
        if a.get('status') == CONFIRMED and a.get('athlete'):
            confirmed.setdefault(a['athlete'], []).append(k)
        else:
            rest.append(k)

    cards = []
    for aid, members in confirmed.items():
        cards.append({'id': f'athlete:{aid}', 'members': members,
                      'representative': _representative(profiles, members, w_boat),
                      'athlete': aid, 'level': CONFIRMED,
                      'name': _bank_name(banks, names, aid), 'number': None,
                      'score': None, 'candidates': [], 'similar_to': None,
                      'maybe': None})
    cards.sort(key=lambda c: (-len(c['members']), str(c['name']).casefold()))

    sub = {k: profiles[k] for k in rest}
    alone_set = set(separate or ())
    alone = [k for k in rest if k in alone_set]
    groups = ag.group_attempts({k: p for k, p in sub.items() if k not in alone},
                               threshold, w_boat)
    groups += [{'members': [k], 'representative': k, 'cohesion': 1.0} for k in alone]
    free = ag.suggest_names(groups, sub, banks, w_boat=w_boat)
    roster = roster_of(cards, groups, free, selected)
    sugg = ag.suggest_names(groups, sub, banks, roster=roster, w_boat=w_boat) \
        if roster else free
    group_cards = []
    by_auto = {}
    for g, s, f in zip(groups, sugg, free):
        # меню - кандидаты из всей библиотеки (выбор за пользователем);
        # состав влияет только на подпись
        scores = ag._group_scores(g, sub, banks, w_boat)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_MENU_CANDIDATES]
        hint = ag.next_group_hint(confirmed, g, profiles, w_boat) if confirmed else None
        level = s['level']
        athlete = s['athlete']
        card = {'id': f"group:{g['representative']}", 'members': list(g['members']),
                'representative': g['representative'], 'athlete': athlete,
                'level': level,
                'name': _bank_name(banks, names, athlete) if athlete else None,
                'number': None, 'score': s['score'],
                'candidates': [(k, _bank_name(banks, names, k), round(v, 4)) for k, v in ranked],
                'similar_to': (hint[0], _bank_name(banks, names, hint[0]), hint[1]) if hint else None,
                'maybe': None}
        outside = s['not_in_roster']
        if outside is None and roster and level == ag.LEVEL_NONE \
                and f['level'] != ag.LEVEL_NONE and f['athlete'] not in roster:
            outside = f['athlete']   # подсказка вне состава
        if outside:
            card['maybe'] = (outside, _bank_name(banks, names, outside))
        # две группы с одним автоматически узнанным именем - одна карточка
        # (отделённая пользователем попытка - всегда своя)
        apart = g['members'][0] in alone_set
        if level == ag.LEVEL_AUTO and athlete in by_auto and not apart:
            prev = by_auto[athlete]
            prev['members'] += card['members']
            prev['representative'] = _representative(profiles, prev['members'], w_boat)
            continue
        if level == ag.LEVEL_AUTO and not apart:
            by_auto[athlete] = card
        group_cards.append(card)
    group_cards.sort(key=lambda c: (-len(c['members']), c['members'][0]))
    n = 0
    for c in group_cards:
        if c['level'] == ag.LEVEL_NONE:
            n += 1
            c['number'] = n
    return cards + group_cards


def roster_of(confirmed_cards, groups, suggestions, selected):
    """Состав: атлеты подтверждённых карточек и auto-групп (без
    ограничения состава), у которых отмечены все разметки."""
    if selected is None:
        return set()
    selected = set(selected)
    roster = {c['athlete'] for c in confirmed_cards
              if c['members'] and all(m in selected for m in c['members'])}
    for g, s in zip(groups, suggestions):
        if s['level'] == ag.LEVEL_AUTO and all(m in selected for m in g['members']):
            roster.add(s['athlete'])
    return roster


def card_check_state(card, selected):
    """'all' | 'some' | 'none' - сколько разметок карточки отмечено
    (selected - множество ключей отмеченных разметок)."""
    k = sum(1 for m in card['members'] if m in selected)
    return 'all' if k == len(card['members']) else ('none' if k == 0 else 'some')


def selection_counts(cards, selected):
    """(отмечено разметок в ленте, всего разметок в ленте)."""
    members = [m for c in cards for m in c['members']]
    return sum(1 for m in members if m in selected), len(members)


# === Имя группы: подтверждение / сброс ===

def resolve_athlete(library, key, name):
    """Атлет библиотеки для выбранного в меню имени: локальный uuid как
    есть; атлет банка ('<bank>:<id>') - локальный с тем же именем (или
    новый) со связью same_as; key None («Новый атлет…») - по имени
    (find_by_name или create). -> (uuid, создан ли сейчас)."""
    if key is not None and ':' not in str(key) and key in library.index['athletes']:
        return key, False
    aid = library.find_by_name(name)
    created = aid is None
    if created:
        aid = library.create(name)
    if key is not None and ':' in str(key):
        bank_id, bank_aid = str(key).split(':', 1)
        library.link(aid, bank_id, bank_aid)
    return aid, created


def best_samples(profiles, members, limit, w_boat=ag.W_BOAT):
    """Лучшие образцы группы для библиотеки: разметки, ближе всего к
    остальным (средняя похожесть = quality). -> [(ключ, quality)]."""
    members = [m for m in members if m in profiles]
    if not members:
        return []
    if len(members) == 1:
        return [(members[0], 1.0)]
    S = ag.sim_matrix(profiles, members, w_boat)
    q = (S.sum(axis=1) - 1.0) / (len(members) - 1)
    order = sorted(range(len(members)), key=lambda i: (-q[i], members[i]))
    if len(members) >= OUTLIER_MIN_SIZE:
        # выбросы (возможно, другой человек) в образцы не берутся
        kept = [i for i in order if q[i] >= OUTLIER_SIM]
        order = kept or order[:1]
    return [(members[i], round(float(q[i]), 4)) for i in order[:limit]]


def sample_source(day_tag, key):
    """source образца библиотеки из разметки: «день/разметка»."""
    return f"{day_tag}/{key}"


def confirm(library, day_data, day_tag, members, profiles, athlete_id, created,
            limit=None, exclude=()):
    """Подтверждение имени группы: лучшие образцы - в библиотеку (с
    source разметки), разметки - confirmed в athletes.yaml дня; если
    атлет создан этим подтверждением - запоминается в day_data
    ['created_athletes'] (для reset). exclude - разметки, которые
    подтверждаются, но в образцы не идут (выбросы относительно уже
    подтверждённых попыток атлета). -> число добавленных образцов."""
    import athlete_library as al
    added = 0
    # в библиотеку - только профили текущей версии (track/v1)
    pool = [m for m in members if m not in set(exclude)]
    for k, q in best_samples(ag.comparable(profiles), pool, limit or al.MAX_SAMPLES):
        p = profiles[k]
        if library.add_sample(athlete_id, p['vest'], p['boat'], quality=q,
                              source=sample_source(day_tag, k)):
            added += 1
    assign(day_data, members, athlete_id)
    if created:
        lst = day_data.setdefault('created_athletes', [])
        if athlete_id not in lst:
            lst.append(athlete_id)
    return added


def assign(day_data, members, athlete_id):
    for m in members:
        da.set_attempt(day_data, m, athlete_id, CONFIRMED)


def reset(day_data, members, library=None, day_tag=None):
    """Снимает подтверждение с разметок. С library - убирает из
    библиотеки образцы, пришедшие из этих разметок; атлет, созданный
    подтверждением этого дня и оставшийся без образцов и без других
    подтверждённых попыток дня, удаляется из библиотеки.
    -> (удалено образцов, [удалённые атлеты])."""
    athletes = []
    for m in members:
        a = day_data['attempts'].pop(m, None)
        if a and a.get('athlete') and a['athlete'] not in athletes:
            athletes.append(a['athlete'])
    if library is None:
        return 0, []
    removed, forgotten = 0, []
    sources = [sample_source(day_tag, m) for m in members]
    created = day_data.get('created_athletes') or []
    for aid in athletes:
        if aid not in library.index['athletes']:
            continue
        removed += library.remove_samples(aid, sources)
        still_used = any(a.get('athlete') == aid for a in day_data['attempts'].values())
        if aid in created and not still_used and library.sample_count(aid) == 0:
            library.forget(aid)
            created.remove(aid)
            forgotten.append(aid)
    if 'created_athletes' in day_data and not created:
        del day_data['created_athletes']
    return removed, forgotten


def transfer_cut(day_data, key, clip_name):
    """Разметка нарезана: привязка переезжает с ключа разметки на имя
    клипа (отделённая разметка остаётся отделённой, признанный выброс -
    признанным). -> True, если было что переносить."""
    moved = False
    for lst in ('separate', 'outliers_ok'):
        keys = day_data.get(lst) or []
        if key in keys:
            keys[keys.index(key)] = clip_name
            moved = True
    a = day_data['attempts'].pop(key, None)
    if a is None:
        return moved
    day_data['attempts'][clip_name] = a
    return True


# === Лента для нарезанных клипов дня ===

def clip_cards(clips, profiles, day_attempts, banks, names=None, w_boat=ag.W_BOAT,
               separate=None, threshold=ag.GROUP_THRESHOLD):
    """Карточки ленты для нарезанных клипов (attempt_profiles.npz; ключи -
    имена клипов). Как build_cards, но имя группе без подтверждённых
    ставится сплошным (auto), только если правило по группам дня
    (tiles_model.apply_suggestions) уже подписало так все её клипы;
    иначе - не выше подсказки «Имя?». Состава (отметок) у клипов нет.
    separate - отделённые клипы («Отделить»): каждый - своя карточка.
    threshold - порог групп (ползунок детализации)."""
    cards = build_cards(clips, profiles, day_attempts, banks, names,
                        selected=None, threshold=threshold, w_boat=w_boat,
                        separate=separate)
    for c in cards:
        if c['level'] != ag.LEVEL_AUTO:
            continue
        labels = [(day_attempts or {}).get(m) or {} for m in c['members']]
        if not all(a.get('athlete') == c['athlete'] and a.get('level') == ag.LEVEL_AUTO
                   for a in labels):
            c['level'] = ag.LEVEL_HINT
    return cards


def new_people_cards(cards, min_size=2):
    """Группы (от min_size попыток) без подтверждённых попыток и без
    кандидата в библиотеке - новые люди, которых нужно назвать
    (одиночки - в «Остальных», collapse_rest)."""
    return [c for c in cards if c['level'] == ag.LEVEL_NONE
            and len(c['members']) >= min_size]


# === Подача карточек: «Остальные», похожие группы, цвет группы ===

# цвета групп (метка на карточке ленты и на плитке разметки)
GROUP_COLORS = ('#e53935', '#1e88e5', '#43a047', '#fb8c00', '#8e24aa', '#00acc1',
                '#6d4c41', '#c0ca33', '#d81b60', '#3949ab', '#00897b', '#f4511e',
                '#5e35b1', '#7cb342', '#546e7a', '#fdd835')


def collapse_rest(cards, min_size=2):
    """Одиночки (меньше min_size попыток) без уверенного имени (none/hint)
    сворачиваются в «Остальные»: на 25.08 при пороге 0.89 из 49 групп 29 -
    одиночки (короткие/нечёткие разметки), реальных атлетов ~10-12.
    -> (основные карточки, свёрнутые). Номера «Атлет N» - заново: сначала
    основные, затем свёрнутые."""
    main, rest = [], []
    for c in cards:
        small = len(c['members']) < min_size
        if small and c['level'] in (ag.LEVEL_NONE, ag.LEVEL_HINT):
            rest.append(c)
        else:
            main.append(c)
    n = 0
    for c in main + rest:
        if c['level'] == ag.LEVEL_NONE:
            n += 1
            c['number'] = n
    return main, rest


def nearest_groups(cards, profiles, w_boat=ag.W_BOAT):
    """Для каждой карточки - ближайшая другая карточка (средняя похожесть
    попыток двух групп): card['nearest'] = (id другой карточки, похожесть)
    или None. Чтобы быстро сверить, не один ли это атлет."""
    keys = [m for c in cards for m in c['members'] if m in profiles]
    if len(cards) < 2 or not keys:
        for c in cards:
            c['nearest'] = None
        return cards
    idx = {k: i for i, k in enumerate(keys)}
    S = ag.sim_matrix(profiles, keys, w_boat)
    rows = [[idx[m] for m in c['members'] if m in idx] for c in cards]
    for i, c in enumerate(cards):
        best = None
        for j, d in enumerate(cards):
            if i == j or not rows[i] or not rows[j]:
                continue
            s = float(S[np.ix_(rows[i], rows[j])].mean())
            if best is None or s > best[1]:
                best = (d['id'], round(s, 4))
        c['nearest'] = best
    return cards


def assign_colors(cards):
    """card['color'] по порядку карточек (палитра по кругу)."""
    for i, c in enumerate(cards):
        c['color'] = GROUP_COLORS[i % len(GROUP_COLORS)]
    return cards


def member_index(cards):
    """{ключ разметки: карточка} - для метки на плитке разметки."""
    return {m: c for c in cards for m in c['members']}


def outliers(profiles, members, others, threshold=OUTLIER_SIM, w_boat=ag.W_BOAT):
    """Попытки группы members, не похожие на остальных её попыток
    (средняя похожесть < threshold), - возможно, другой человек.
    others - {метка: [ключи]} других групп/атлетов: с какой из них выброс
    схож больше, чем со своими. -> {ключ: (своя похожесть, метка | None,
    похожесть на неё | None)}."""
    profiles = ag.comparable(profiles)
    members = [m for m in members if m in profiles]
    if len(members) < OUTLIER_MIN_SIZE:
        return {}
    other = {lab: [k for k in ks if k in profiles and k not in members]
             for lab, ks in (others or {}).items()}
    other = {lab: ks for lab, ks in other.items() if ks}
    keys = members + [k for ks in other.values() for k in ks]
    idx = {k: i for i, k in enumerate(keys)}
    S = ag.sim_matrix(profiles, keys, w_boat)
    mi = [idx[m] for m in members]
    out = {}
    for m in members:
        i = idx[m]
        own = float((S[i, mi].sum() - 1.0) / (len(mi) - 1))
        if own >= threshold:
            continue
        best = None
        for lab, ks in other.items():
            s = float(S[i, [idx[k] for k in ks]].mean())
            if s > own and (best is None or s > best[1]):
                best = (lab, round(s, 4))
        out[m] = (round(own, 4), best[0] if best else None, best[1] if best else None)
    return out


def card_outliers(cards, profiles, w_boat=ag.W_BOAT):
    """Выбросы подтверждённых карточек: card['outliers'] = {ключ: (своя
    похожесть, id карточки, на которую похож больше | None, похожесть)}."""
    for c in cards:
        c['outliers'] = {}
        if c['level'] != CONFIRMED or len(c['members']) < OUTLIER_MIN_SIZE:
            continue
        others = {d['id']: d['members'] for d in cards if d is not c}
        c['outliers'] = outliers(profiles, c['members'], others, w_boat=w_boat)
    return cards


# === Что стоит за догадкой: похожесть попыток на свою группу ===

AFFINITY_OK = 0.7     # попытка уверенно похожа на остальные попытки группы


def member_affinity(profiles, members, w_boat=ag.W_BOAT):
    """Средняя похожесть каждой попытки группы на остальные её попытки.
    -> {ключ: похожесть}; у группы из одной попытки - пусто."""
    profiles = ag.comparable(profiles)
    members = [m for m in members if m in profiles]
    if len(members) < 2:
        return {}
    S = ag.sim_matrix(profiles, members, w_boat)
    q = (S.sum(axis=1) - 1.0) / (len(members) - 1)
    return {m: round(float(v), 4) for m, v in zip(members, q)}


def card_affinity(cards, profiles, w_boat=ag.W_BOAT):
    """card['affinity'] = {ключ: похожесть на группу}; card['confidence'] =
    доля попыток, уверенно похожих на группу (None - одна попытка)."""
    for c in cards:
        aff = member_affinity(profiles, c['members'], w_boat)
        c['affinity'] = aff
        c['confidence'] = (sum(1 for v in aff.values() if v >= AFFINITY_OK) / len(aff)) \
            if aff else None
    return cards


def filter_order(card):
    """Попытки карточки для фильтра сетки: от самой непохожей на группу к
    самой похожей (сначала то, что стоит проверить)."""
    aff = card.get('affinity') or {}
    return sorted(card['members'], key=lambda m: (aff.get(m, 1.0), m))
