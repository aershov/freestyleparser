"""Лента «Атлеты дня» над разметками скана (линия 2.x).

Видна при «Узнавать атлетов» (processing.yaml athletes_enabled) и если у
ненарезанных разметок дня есть профили атлетов (candidate_profiles.npz).
Карточка на атлета/группу (ribbon_model.build_cards): превью, число
попыток, подпись (имя / «Имя?» / «Атлет N»), чекбокс - отметить все
разметки группы для «Нарезать». Клик по подписи - меню имён: выбор
имени = подтверждение (атлет в библиотеке, образцы, athletes.yaml дня).

Те же карточки - для нарезанных клипов дня (вид «Группы дня» вместо
сетки попыток, _render_clips_view): источник - attempt_profiles.npz и
превью клипов, без галочек «Нарезать»; двойной клик открывает клип;
после именования группы правило подписей по группам пересчитывается.
Источник карточки - card['src'] ('cands' | 'clips').

Методы приложения - в AthletesRibbonMixin (FreestyleParserApp наследует).
Логика без UI - ribbon_model.py.
"""

import logging
import os
import threading
import tkinter as tk
from tkinter import simpledialog

import i18n
import ribbon_model as rm

CARD_W, CARD_H = 120, 90


class AthletesRibbonMixin:
    """Лента «Атлеты дня» (см. docstring модуля)."""

    # === Данные ===

    def _ribbon_library(self):
        lib = getattr(self, '_athlete_library', None)
        if lib is None:
            from athlete_library import AthleteLibrary
            lib = self._athlete_library = AthleteLibrary(self._app_folder)
        return lib

    def _ribbon_lock_obj(self):
        lock = getattr(self, '_ribbon_lock', None)
        if lock is None:
            lock = self._ribbon_lock = threading.Lock()
        return lock

    def _ribbon_enabled(self):
        return bool((getattr(self, 'processing_params', None) or {})
                    .get('athletes_enabled', 0.0))

    def _ribbon_pending(self):
        """{ключ разметки: кандидат} ненарезанных разметок (порядок сетки)."""
        with self._candidates_lock:
            return {rm.cand_key(c['file'], c['start']): c
                    for c in self.candidates if c['status'] == 'pending'}

    def _ribbon_cards(self, pending):
        import day_athletes as da
        profiles = self.attribution.load_candidate_profiles()
        if not any(k in profiles for k in pending):
            return []
        lib = self._ribbon_library()
        names = {k: a.get('name') for k, a in lib.athletes().items()}
        day = da.load_day(self.output_folder)
        selected = {k for k, c in pending.items() if c.get('selected')}
        self._ribbon_selected_at_render = selected
        return rm.build_cards(list(pending), profiles, day['attempts'],
                              lib.matching_banks(), names, selected=selected)

    def _ribbon_day_tag(self):
        return os.path.basename(os.path.normpath(self.output_folder))

    # === Отрисовка ===

    def _render_athletes_ribbon(self, next_row, max_cols):
        """Лента над разметками (ряд next_row сетки панели попыток).
        -> следующий свободный ряд."""
        self._ribbon_vars = []
        self._ribbon_count_label = None
        if not self._ribbon_enabled() or not getattr(self, 'output_folder', None):
            return next_row
        pending = self._ribbon_pending()
        if not pending:
            return next_row
        try:
            cards = self._ribbon_cards(pending)
        except Exception as e:
            self.log(i18n.tr("Ошибка ленты атлетов: {err}", err=e), logging.WARNING)
            return next_row
        if not cards:
            return next_row
        self._ribbon_pending_map = pending
        for c in cards:
            c['src'] = 'cands'

        box = tk.Frame(self.attempts_scrollable_frame)
        box.grid(row=next_row, column=0, columnspan=max_cols, sticky='w',
                 padx=5, pady=(12, 2))
        head = tk.Frame(box)
        head.pack(fill=tk.X)
        tk.Label(head, text=i18n.tr("—— Атлеты дня ({n}) ——", n=len(cards)),
                 fg="#555555").pack(side=tk.LEFT)
        self._ribbon_count_label = tk.Label(head, fg="#555555")
        self._ribbon_count_label.pack(side=tk.LEFT, padx=10)
        self._attach_tooltip(head, i18n.tr(
            "Разметки, сгруппированные по атлетам. Галочка группы отмечает\n"
            "все её разметки для «Нарезать»; клик по подписи - назвать атлета."))

        grid = tk.Frame(box)
        grid.pack(fill=tk.X)
        per_row = max(1, max_cols * 2)
        for i, card in enumerate(cards):
            row, col = divmod(i, per_row)
            self._make_ribbon_card(grid, card, row, col)
        self._ribbon_refresh_checks()
        return next_row + 1

    def _make_ribbon_card(self, parent, card, row, col):
        frame = tk.Frame(parent, bd=1, relief=tk.GROOVE)
        frame.grid(row=row, column=col, padx=3, pady=3, sticky='n')
        clips = card.get('src') == 'clips'
        if clips:
            rep = card['representative']
            thumb = os.path.join(self.output_folder, f"{os.path.splitext(rep)[0]}.jpg")
        else:
            rep = self._ribbon_pending_map.get(card['representative'])
            thumb = rep.get('thumbnail') if rep else None
        img_label = None
        if thumb and os.path.exists(thumb):
            try:
                photo = self._fit_photo(thumb, CARD_W, CARD_H)
                img_label = tk.Label(frame, image=photo)
                img_label.image = photo
                img_label.pack()
            except Exception:
                img_label = None

        row_f = tk.Frame(frame)
        row_f.pack(fill=tk.X)
        var = tk.StringVar(value='none')
        if not clips:
            cb = tk.Checkbutton(row_f, variable=var, onvalue='all', offvalue='none',
                                tristatevalue='some',
                                command=lambda c=card, v=var: self._ribbon_toggle(c, v))
            cb.pack(side=tk.LEFT)
        text, fg, font = self._ribbon_label_style(card)
        name = tk.Label(row_f, text=text, fg=fg, font=font, cursor='hand2')
        name.pack(side=tk.LEFT)
        tk.Label(row_f, text=f"×{len(card['members'])}", fg='#777777').pack(side=tk.LEFT, padx=(4, 0))
        if card.get('maybe') and card['level'] != rm.CONFIRMED:
            tk.Label(frame, text=i18n.tr("возможно, это {name}", name=card['maybe'][1]),
                     fg='#e65100', font=('Arial', 8)).pack()

        for w in (name, img_label):
            if w is not None:
                w.bind('<Button-1>', lambda e, c=card: self._ribbon_menu(e, c))
                self._attach_tooltip(w, self._ribbon_tooltip(card))
        if img_label is not None and rep is not None:
            if clips:
                img_label.bind('<Double-Button-1>', lambda e, n=rep: self.show_attempt_video(n))
            else:
                img_label.bind('<Double-Button-1>', lambda e, c=rep: self.show_candidate_video(c))
        if not clips:
            self._ribbon_vars.append((card, var))

    def _ribbon_label_style(self, card):
        level = card['level']
        if level == rm.CONFIRMED:
            return card['name'], '#1b5e20', ('Arial', 10, 'bold')
        if level == 'auto':
            return card['name'], '#000000', ('Arial', 10)
        if level == 'hint':
            return i18n.tr("{name}?", name=card['name']), '#888888', ('Arial', 10, 'italic')
        return i18n.tr("Атлет {n}", n=card['number']), '#888888', ('Arial', 10)

    def _ribbon_tooltip(self, card):
        lines = [i18n.tr("Попыток: {count}", count=len(card['members']))]
        if card.get('src') == 'clips':
            lines.append(", ".join(card['members'][:8])
                         + (" …" if len(card['members']) > 8 else ""))
        if card['level'] == rm.CONFIRMED:
            lines.append(i18n.tr("Подтверждено"))
        for _k, name, score in card['candidates']:
            lines.append(f"{name} — {score * 100:.0f}%")
        if card.get('similar_to'):
            _a, name, score = card['similar_to']
            lines.append(i18n.tr("Похоже на группу «{name}» — {pct:.0f}%",
                                 name=name, pct=score * 100))
        lines.append(i18n.tr("Клик - выбрать имя"))
        return "\n".join(lines)

    # === Отметка для нарезки ===

    def _ribbon_selected(self):
        pending = getattr(self, '_ribbon_pending_map', {}) or {}
        return {k for k, c in pending.items() if c.get('selected')}

    def _ribbon_refresh_checks(self):
        """Состояние чекбоксов карточек и счётчик «Выбрано N из M» - по
        отметкам разметок (в т.ч. снятым/поставленным в сетке)."""
        vars_ = getattr(self, '_ribbon_vars', None) or []
        if not vars_:
            return
        selected = self._ribbon_selected()
        if selected != getattr(self, '_ribbon_selected_at_render', selected):
            # отметки меняют состав тренировки - подписи пересчитываются
            self.need_update_attempts = True
        try:
            for card, var in vars_:
                var.set(rm.card_check_state(card, selected))
            n, total = rm.selection_counts([c for c, _ in vars_], selected)
            if self._ribbon_count_label is not None:
                self._ribbon_count_label.config(
                    text=i18n.tr("Выбрано {n} из {total}", n=n, total=total))
        except tk.TclError:
            pass   # лента перерисовывается

    def _ribbon_toggle(self, card, var):
        value = var.get() == 'all'
        pending = getattr(self, '_ribbon_pending_map', {}) or {}
        with self._candidates_lock:
            for k in card['members']:
                c = pending.get(k)
                if c is not None:
                    c['selected'] = value
        for k in card['members']:
            c = pending.get(k)
            v = self.candidate_vars.get(self._candidate_key(c)) if c is not None else None
            if v is not None:
                v.set(value)
        self.save_candidates()
        self.update_cut_button_state()
        self._ribbon_refresh_checks()

    # === Имя группы ===

    def _ribbon_menu(self, event, card):
        menu = tk.Menu(self.root, tearoff=0)
        shown = set()
        if card.get('maybe') and card['level'] != rm.CONFIRMED:
            key, name = card['maybe']
            shown.add(key)
            menu.add_command(label=i18n.tr("Возможно, это {name}", name=name),
                             command=lambda k=key, n=name: self._ribbon_assign(card, k, n))
        for key, name, score in card['candidates']:
            if key in shown:
                continue
            shown.add(key)
            menu.add_command(label=f"{name} — {score * 100:.0f}%",
                             command=lambda k=key, n=name: self._ribbon_assign(card, k, n))
        if card.get('similar_to') and card['similar_to'][0] not in shown:
            key, name, score = card['similar_to']
            shown.add(key)
            menu.add_command(label=i18n.tr("Как у группы «{name}» — {pct:.0f}%",
                                           name=name, pct=score * 100),
                             command=lambda k=key, n=name: self._ribbon_assign(card, k, n))
        lib = self._ribbon_library()
        everyone = sorted(((a.get('name') or '', k) for k, a in lib.athletes().items()),
                          key=lambda t: t[0].casefold())
        if everyone:
            sub = tk.Menu(menu, tearoff=0)
            for name, key in everyone:
                sub.add_command(label=name,
                                command=lambda k=key, n=name: self._ribbon_assign(card, k, n))
            if menu.index('end') is not None:
                menu.add_separator()
            menu.add_cascade(label=i18n.tr("Все атлеты"), menu=sub)
        menu.add_command(label=i18n.tr("Новый атлет…"),
                         command=lambda: self._ribbon_new_athlete(card))
        if card['level'] == rm.CONFIRMED:
            menu.add_separator()
            menu.add_command(label=i18n.tr("Сбросить"),
                             command=lambda: self._ribbon_reset(card))
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def _ribbon_new_athlete(self, card):
        name = simpledialog.askstring(i18n.tr("Новый атлет"), i18n.tr("Имя атлета:"),
                                      parent=self.root)
        if name and name.strip():
            self._ribbon_assign(card, None, name.strip())

    def _ribbon_assign(self, card, key, name):
        """Выбор имени = подтверждение: атлет в библиотеке (найти/создать),
        лучшие образцы группы - в библиотеку, разметки группы - confirmed
        в athletes.yaml дня."""
        import day_athletes as da
        clips = card.get('src') == 'clips'
        try:
            lib = self._ribbon_library()
            profiles = self._load_profile_store() if clips \
                else self.attribution.load_candidate_profiles()
            with self._ribbon_lock_obj():
                day = da.load_day(self.output_folder)
                if card['level'] == rm.CONFIRMED:
                    # переименование группы: прежнее подтверждение и его
                    # образцы снимаются
                    rm.reset(day, card['members'], lib, self._ribbon_day_tag())
                aid, created = rm.resolve_athlete(lib, key, name)
                added = rm.confirm(lib, day, self._ribbon_day_tag(), card['members'],
                                   profiles, aid, created)
                if clips:
                    self._clips_resuggest(day, profiles, lib)
                da.save_day(self.output_folder, day)
            self.log(i18n.tr("Атлет {name}: {n} разметок, образцов в библиотеку: {k}",
                             name=lib.name(aid), n=len(card['members']), k=added))
        except Exception as e:
            self.log(i18n.tr("Ошибка ленты атлетов: {err}", err=e), logging.ERROR)
        self.need_update_attempts = True

    def _ribbon_reset(self, card):
        """Снимает подтверждение с разметок карточки и убирает из
        библиотеки образцы, добавленные из них (атлет, созданный этим
        подтверждением и оставшийся без образцов, удаляется)."""
        import day_athletes as da
        try:
            lib = self._ribbon_library()
            with self._ribbon_lock_obj():
                day = da.load_day(self.output_folder)
                removed, forgotten = rm.reset(day, card['members'], lib,
                                              self._ribbon_day_tag())
                if card.get('src') == 'clips':
                    self._clips_resuggest(day, self._load_profile_store(), lib)
                da.save_day(self.output_folder, day)
            self.log(i18n.tr("Подтверждение снято: {n} разметок, образцов убрано: {k}, "
                             "атлетов удалено: {a}", n=len(card['members']),
                             k=removed, a=len(forgotten)))
        except Exception as e:
            self.log(i18n.tr("Ошибка ленты атлетов: {err}", err=e), logging.ERROR)
        self.need_update_attempts = True

    # === Нарезка ===

    def _ribbon_on_cut(self, src, start, clip_name):
        """Разметка нарезана в clip_name: подтверждённое имя переезжает на
        имя клипа (вызывается из потока нарезки)."""
        import day_athletes as da
        folder = getattr(self, 'output_folder', None)
        if not folder or not os.path.exists(da.day_file(folder)):
            return
        try:
            with self._ribbon_lock_obj():
                day = da.load_day(folder)
                if rm.transfer_cut(day, rm.cand_key(src, start), clip_name):
                    da.save_day(folder, day)
        except Exception as e:
            self.log(i18n.tr("Ошибка ленты атлетов: {err}", err=e), logging.WARNING)

    # === Группы дня для нарезанных клипов ===

    def _day_clips(self):
        folder = getattr(self, 'output_folder', None)
        if not folder or not os.path.isdir(folder):
            return []
        return sorted(f for f in os.listdir(folder) if f.endswith('.mp4'))

    def _clips_resuggest(self, day, profiles, lib):
        """Пересчёт подписей по группам дня (после именования группы
        клипов): группы с подтверждённым атлетом получают авто."""
        import tiles_model as tm
        tm.canonicalize_day(day, lib.canonical)
        tm.apply_suggestions(day, profiles, lib.matching_banks(), self._day_clips(),
                             lib.canonical)

    def _clip_cards(self, day=None):
        """Карточки групп нарезанных клипов дня (кэш по файлам дня и
        библиотеки). -> [] без профилей."""
        import day_athletes as da
        folder = self.output_folder
        clips = self._day_clips()
        lib = self._ribbon_library()

        def mtime(p):
            try:
                return os.path.getmtime(p)
            except OSError:
                return 0
        key = (folder, tuple(clips), mtime(os.path.join(folder, 'attempt_profiles.npz')),
               mtime(da.day_file(folder)),
               mtime(os.path.join(lib.root, 'index.yaml')) if hasattr(lib, 'root') else 0,
               len(lib.athletes()))
        cache = getattr(self, '_clip_cards_cache', None)
        if cache and cache[0] == key:
            return cache[1]
        profiles = self._load_profile_store()
        if day is None:
            day = self._load_day_athletes()
        names = {k: a.get('name') for k, a in lib.athletes().items()}
        cards = rm.clip_cards(clips, profiles, day['attempts'], lib.matching_banks(), names)
        for c in cards:
            c['src'] = 'clips'
        self._clip_cards_cache = (key, cards)
        return cards

    def open_clips_view(self, mode):
        """Вид «Группы дня» вместо сетки: mode 'new' - только новые люди,
        'all' - все группы."""
        self._clips_view = mode
        self.update_attempt_thumbnails()

    def close_clips_view(self):
        self._clips_view = None
        self.update_attempt_thumbnails()

    def _render_clips_view(self, max_cols):
        """Карточки групп клипов в панели попыток (вместо сетки)."""
        mode = getattr(self, '_clips_view', None)
        frame = self.attempts_scrollable_frame
        head = tk.Frame(frame)
        head.grid(row=0, column=0, columnspan=max_cols, sticky='w', padx=5, pady=(6, 2))
        tk.Button(head, text=i18n.tr("← К попыткам"),
                  command=self.close_clips_view).pack(side=tk.LEFT)
        try:
            cards = self._clip_cards(self._tiles_day)
        except Exception as e:
            self.log(i18n.tr("Ошибка ленты атлетов: {err}", err=e), logging.WARNING)
            cards = []
        shown = rm.new_people_cards(cards) if mode == 'new' else cards
        title = i18n.tr("Новые люди: {n} групп — клик по подписи, чтобы назвать",
                        n=len(shown)) if mode == 'new' \
            else i18n.tr("Группы дня: {n}", n=len(shown))
        tk.Label(head, text=title, fg="#555555").pack(side=tk.LEFT, padx=10)
        other = 'all' if mode == 'new' else 'new'
        tk.Button(head, text=i18n.tr("Все группы") if other == 'all'
                  else i18n.tr("Только новые"),
                  command=lambda: self.open_clips_view(other)).pack(side=tk.LEFT)
        self._attach_tooltip(head, i18n.tr(
            "Нарезанные попытки дня, сгруппированные по похожести атлета.\n"
            "Клик по подписи - назвать группу; двойной клик по превью - видео.\n"
            "После имени остальные попытки подписываются заново."))
        if not shown:
            tk.Label(frame, text=i18n.tr("Групп нет: сначала «Определить атлетов»")
                     if not cards else i18n.tr("Все группы названы или узнаны"),
                     fg='#888888').grid(row=1, column=0, columnspan=max_cols, pady=20)
            return
        grid = tk.Frame(frame)
        grid.grid(row=1, column=0, columnspan=max_cols, sticky='w', padx=5)
        per_row = max(1, max_cols * 2)
        for i, card in enumerate(shown):
            r, c = divmod(i, per_row)
            self._make_ribbon_card(grid, card, r, c)
