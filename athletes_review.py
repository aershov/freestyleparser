"""«На проверку» по группам дня (линия 2.x).

Фильтр «На проверку» над сеткой (виден при «Узнавать атлетов») открывает
вид проверки вместо сетки попыток: спорные попытки (подсказки «Имя?» и
auto, «⚠ похоже, тут двое») идут группами (review_model.review_queue).
Одна группа на экране: её попытки крупно, подсказанное имя и действия
- «✓ Это <имя>» - подтвердить всю группу (кроме отделённых);
- «Другой человек…» - меню имён (как у карточек ленты, с «Новый атлет…»);
- «Отделить» под попыткой - убрать её из группы (без подписи, в группы
  дня больше не сливается);
- у выбросов подтверждённой группы - «✓ Всё-таки <имя>» (⚠ больше не
  показывается) и «Отделить все».
Счётчик «группа i из N», «← Назад» / «Пропустить →»; после действия
показывается следующая группа. «Списком» - прежний плоский фильтр.
В очереди - и нарезанные клипы, и ненарезанные разметки скана (карточки
ленты «Атлеты дня» с именем auto/hint и выбросы подтверждённых).

Логика без UI - review_model.py. Методы приложения - в
AthletesReviewMixin (FreestyleParserApp наследует).
"""

import logging
import os
import tkinter as tk

import i18n
import review_model as rv
import ribbon_model as rm
import tiles_model as tm

REVIEW_W, REVIEW_H = 320, 240   # попытка группы крупно


class _At:
    """Точка для меню, открываемого кнопкой (как event у <Button-1>)."""

    def __init__(self, widget):
        self.x_root = widget.winfo_rootx()
        self.y_root = widget.winfo_rooty() + widget.winfo_height()


class AthletesReviewMixin:
    """«На проверку» по группам (см. docstring модуля)."""

    # === Очередь ===

    def _review_queue(self, day=None):
        """Очередь проверки: группы нарезанных клипов + карточки ленты
        разметок скана. Заодно - карточки по (src, id) для пояснений ⚠."""
        if day is None:
            day = self._load_day_athletes()
        lib = self._ribbon_library()
        ok = day.get(rv.OUTLIERS_OK)
        clip_cards = self._clip_cards(day)
        queue = rv.review_queue(clip_cards, day['attempts'], self._day_clips(),
                                lib.canonical, ok)
        by_id = {('clips', c['id']): c for c in clip_cards}
        pending = self._ribbon_pending() if getattr(self, 'candidates', None) else {}
        if pending:
            self._ribbon_pending_map = pending
            main, rest = self._ribbon_cards(pending)
            queue = rv.merge_queues(queue, rv.card_queue(main + rest, ok))
            by_id.update({('cands', c['id']): c for c in main + rest})
        self._review_cards_by_id = by_id
        return queue

    def _review_profiles(self, src):
        if src == 'cands':
            return self.attribution.load_candidate_profiles()
        return getattr(self, '_clip_profiles', None) or self._load_profile_store()

    def _review_chip(self, bar, fallback, active_filter):
        """Фильтр «На проверку (N)»: N - попыток в очереди проверки; клик -
        вид проверки по группам."""
        try:
            n = rv.queue_size(self._review_queue(self._tiles_day))[1]
        except Exception:
            n = fallback
        active = active_filter or getattr(self, '_clips_view', None) == 'review'
        b = tk.Label(bar, text=i18n.tr("На проверку ({n})", n=n), padx=6, pady=1,
                     cursor='hand2', relief=tk.SUNKEN if active else tk.RAISED, bd=1,
                     bg='#cfe3ff' if active else None)
        b.pack(side=tk.LEFT, padx=2)
        b.bind('<Button-1>', lambda e: self.open_review())
        self._attach_tooltip(b, i18n.tr(
            "Спорные подписи - группами: подтвердить группу одним\n"
            "действием, отделить чужие попытки."))

    def open_review(self):
        self._review_cur = None
        self._review_pos = 0
        self._athletes_filter = (tm.F_ALL,)
        self.open_clips_view('review')

    def _review_go(self, idx):
        self._review_cur = None
        self._review_pos = idx
        self.update_attempt_thumbnails()

    def _review_as_list(self):
        """Плоский список спорных попыток (прежний фильтр «На проверку»)."""
        self._athletes_filter = (tm.F_REVIEW,)
        self.close_clips_view()

    # === Отрисовка ===

    def _render_review_view(self, max_cols):
        frame = self.attempts_scrollable_frame
        head = tk.Frame(frame)
        head.grid(row=0, column=0, columnspan=max_cols, sticky='w', padx=5, pady=(6, 2))
        tk.Button(head, text=i18n.tr("← К попыткам"),
                  command=self.close_clips_view).pack(side=tk.LEFT)
        try:
            queue = self._review_queue(self._tiles_day)
        except Exception as e:
            self.log(i18n.tr("Ошибка ленты атлетов: {err}", err=e), logging.WARNING)
            queue = []
        idx = rv.current_index(queue, getattr(self, '_review_cur', None),
                               getattr(self, '_review_pos', 0))
        if idx is None:
            tk.Label(head, text=i18n.tr("На проверку: спорных попыток нет"),
                     fg="#555555").pack(side=tk.LEFT, padx=10)
            return
        g = queue[idx]
        self._review_cur, self._review_pos = g['id'], idx
        n_groups, n_att = rv.queue_size(queue)
        tk.Label(head, text=i18n.tr("На проверку: группа {i} из {n} · попыток {m}",
                                    i=idx + 1, n=n_groups, m=n_att),
                 fg="#555555").pack(side=tk.LEFT, padx=10)
        back = tk.Button(head, text=i18n.tr("← Назад"), command=lambda: self._review_go(idx - 1))
        back.pack(side=tk.LEFT, padx=2)
        skip = tk.Button(head, text=i18n.tr("Пропустить →"),
                         command=lambda: self._review_go(idx + 1))
        skip.pack(side=tk.LEFT, padx=2)
        if idx == 0:
            back.config(state=tk.DISABLED)
        if idx >= n_groups - 1:
            skip.config(state=tk.DISABLED)
        lst = tk.Button(head, text=i18n.tr("Списком"), command=self._review_as_list)
        lst.pack(side=tk.LEFT, padx=(12, 2))
        self._attach_tooltip(lst, i18n.tr("Показать спорные попытки обычной сеткой"))

        box = tk.Frame(frame)
        box.grid(row=1, column=0, columnspan=max_cols, sticky='w', padx=8, pady=(8, 2))
        self._render_review_group(box, g, max_cols)

    def _review_card(self, g):
        """Карточка группы проверки для меню имён ленты (_ribbon_menu /
        _ribbon_assign): кандидаты - по профилям попыток группы."""
        import athlete_groups as ag
        lib = self._ribbon_library()
        banks = lib.matching_banks()
        profiles = ag.comparable(self._review_profiles(g['src']))
        prof = {m: profiles[m] for m in g['members'] if m in profiles}
        cands = []
        if prof and banks:
            scores = ag._group_scores({'members': list(prof)}, prof, banks, ag.W_BOAT)
            cands = [(k, self._athlete_name(k, banks), round(v, 4)) for k, v in
                     sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:rm.MAX_MENU_CANDIDATES]]
        aid = g['athlete']
        return {'id': g['id'], 'members': list(g['members']),
                'representative': g['members'][0], 'athlete': aid,
                'level': rm.CONFIRMED if g['kind'] == rv.KIND_OUTLIERS else g['level'],
                'name': self._athlete_name(aid) if aid else None, 'number': None,
                'score': g.get('score'), 'candidates': cands, 'similar_to': None,
                'maybe': None, 'src': g['src']}

    def _render_review_group(self, box, g, max_cols):
        name = self._athlete_name(g['athlete']) if g['athlete'] else '?'
        n = len(g['members'])
        top = tk.Frame(box)
        top.pack(fill=tk.X, anchor='w')
        if g['kind'] == rv.KIND_OUTLIERS:
            title = i18n.tr("⚠ Похоже, это не {name}", name=name)
            sub = i18n.tr("Подтверждены как {name}, но не похожи на остальные его попытки.",
                          name=name)
            fg = '#e65100'
        else:
            title = i18n.tr("Это {name}?", name=name)
            if g['level'] == 'hint':
                sub = i18n.tr("Подсказка по похожести, не уверена")
            else:
                sub = i18n.tr("Узнан по библиотеке атлетов, не подтверждён")
            if g.get('score') is not None:
                sub += " · " + i18n.tr("похожесть {pct:.0f}%", pct=g['score'] * 100)
            fg = '#1b5e20' if g['level'] != 'hint' else '#555555'
        tk.Label(top, text=title, fg=fg, font=('Arial', 15, 'bold')).pack(side=tk.LEFT)
        tk.Label(top, text=f"×{n}", fg='#777777', font=('Arial', 12)).pack(side=tk.LEFT, padx=6)
        tk.Label(box, text=sub, fg='#666666').pack(anchor='w')

        acts = tk.Frame(box)
        acts.pack(anchor='w', pady=(6, 8))
        if g['kind'] == rv.KIND_OUTLIERS:
            yes = tk.Button(acts, text=i18n.tr("✓ Всё-таки {name}", name=name),
                            command=lambda: self._review_outliers_ok(g))
        else:
            yes = tk.Button(acts, text=i18n.tr("✓ Это {name} ({n})", name=name, n=n),
                            command=lambda: self._review_confirm(g))
        yes.config(font=('Arial', 12, 'bold'), fg='#1b5e20')
        yes.pack(side=tk.LEFT, padx=(0, 6))
        other = tk.Button(acts, text=i18n.tr("Другой человек…"), font=('Arial', 12))
        other.config(command=lambda: self._ribbon_menu(_At(other), self._review_card(g)))
        other.pack(side=tk.LEFT, padx=6)
        self._attach_tooltip(other, i18n.tr(
            "Выбрать другое имя для всей группы\nили завести нового атлета."))
        if g['kind'] == rv.KIND_OUTLIERS and n > 1:
            tk.Button(acts, text=i18n.tr("Отделить все"),
                      command=lambda: self._review_separate(g, g['members'])).pack(
                side=tk.LEFT, padx=6)

        grid = tk.Frame(box)
        grid.pack(anchor='w')
        try:
            width = self.attempts_canvas.winfo_width()
        except Exception:
            width = 0
        per_row = max(1, (width - 30) // (REVIEW_W + 14)) if width > 1 else max(1, max_cols // 2)
        aff = rm.member_affinity(self._review_profiles(g['src']), g['members'])
        thumbs = []
        for i, m in enumerate(g['members']):
            r, c = divmod(i, per_row)
            thumbs.append(self._review_tile(grid, g, m, aff.get(m), r, c))
        self._ensure_crops([t for t in thumbs if t])

    def _review_tile(self, parent, g, key, aff, row, col):
        """Попытка группы крупно: превью (двойной клик - видео), похожесть
        на группу или пояснение ⚠, «Отделить». -> путь превью."""
        cell = tk.Frame(parent, bd=1, relief=tk.GROOVE)
        cell.grid(row=row, column=col, padx=6, pady=6, sticky='n')
        obj, thumb = self._member_thumb({'src': g['src']}, key)
        if thumb and os.path.exists(thumb):
            try:
                photo = self._card_photo(thumb, REVIEW_W, REVIEW_H)
                img = tk.Label(cell, image=photo, cursor='hand2')
                img.image = photo
                img.pack()
                if g['src'] == 'cands':
                    if obj is not None:
                        img.bind('<Double-Button-1>', lambda e, c=obj: self.show_candidate_video(c))
                else:
                    img.bind('<Double-Button-1>', lambda e, k=key: self.show_attempt_video(k))
                self._attach_tooltip(img, i18n.tr("Двойной клик - видео"))
            except Exception:
                pass
        caption = os.path.splitext(key)[0] if g['src'] == 'clips' else key
        tk.Label(cell, text=caption, fg='#555555').pack()
        if g['kind'] == rv.KIND_OUTLIERS:
            warn = self._review_warning(g, key)
            if warn:
                tk.Label(cell, text=warn, fg='#e65100', font=('Arial', 9),
                         wraplength=REVIEW_W, justify='left').pack()
        elif aff is not None:
            good = aff >= rm.AFFINITY_OK
            tk.Label(cell, text=i18n.tr("≈ группа {pct:.0f}%", pct=aff * 100),
                     fg='#2e7d32' if good else '#e65100',
                     font=('Arial', 10, 'normal' if good else 'bold')).pack()
        sep = tk.Button(cell, text=i18n.tr("Отделить"),
                        command=lambda k=key: self._review_separate(g, [k]))
        sep.pack(pady=(2, 4))
        self._attach_tooltip(sep, i18n.tr(
            "Это не он: убрать попытку из группы.\n"
            "Подпись снимается, попытка остаётся без атлета."))
        return thumb

    def _review_warning(self, g, key):
        """Пояснение ⚠ для выброса группы (как на плитке)."""
        cards = getattr(self, '_review_cards_by_id', None) or {}
        card = cards.get((g['src'], g['card_id']))
        o = ((card or {}).get('outliers') or {}).get(key)
        if not o:
            return None
        other = cards.get((g['src'], o[1])) if o[1] else None
        name = self._ribbon_label_style(other)[0] if other else None
        return self._outlier_text(o[0], name, o[2])

    # === Действия ===

    def _review_confirm(self, g):
        """«✓ Это <имя>»: подтвердить группу (образцы - в библиотеку)."""
        card = self._review_card(g)
        self._ribbon_assign(card, g['athlete'], card['name'])

    def _review_outliers_ok(self, g):
        """«✓ Всё-таки <имя>»: выбросы признаны своими, ⚠ больше нет."""
        import day_athletes as da
        try:
            with self._ribbon_lock_obj():
                day = da.load_day(self.output_folder)
                rv.mark_outliers_ok(day, g['members'])
                da.save_day(self.output_folder, day)
            self._clip_cards_cache = None
            self._ribbon_cards_cache = None
        except Exception as e:
            self.log(i18n.tr("Ошибка ленты атлетов: {err}", err=e), logging.ERROR)
        self.need_update_attempts = True

    def _review_separate(self, g, keys):
        """«Отделить»: подпись снимается (подтверждённая - вместе с её
        образцом в библиотеке), попытка больше не сливается в группы дня."""
        import day_athletes as da
        try:
            lib = self._ribbon_library()
            with self._ribbon_lock_obj():
                day = da.load_day(self.output_folder)
                confirmed = [k for k in keys
                             if (day['attempts'].get(k) or {}).get('status') == rm.CONFIRMED]
                if confirmed:
                    rm.reset(day, confirmed, lib, self._ribbon_day_tag())
                rv.separate(day, keys)
                if g['src'] == 'clips':
                    self._clips_resuggest(day, self._load_profile_store(), lib)
                da.save_day(self.output_folder, day)
            self._clip_cards_cache = None
            self._ribbon_cards_cache = None
            name = self._athlete_name(g['athlete']) if g['athlete'] else '?'
            self.log(i18n.tr("Отделено от «{name}»: {n}", name=name, n=len(keys)))
        except Exception as e:
            self.log(i18n.tr("Ошибка ленты атлетов: {err}", err=e), logging.ERROR)
        self.need_update_attempts = True
