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

import athlete_groups as ag
import i18n
import review_model as rv
import ribbon_model as rm
from window_ui import place_popup

CARD_W, CARD_H = 240, 180      # карточка ленты (кроп атлета)
PREVIEW_W, PREVIEW_H = 480, 360  # наведение: крупно
STRIP_W, STRIP_H = 120, 90       # наведение: другие попытки группы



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

    # === Детализация групп (ползунок «Группы: крупнее ... мельче») ===

    def _ribbon_group_level(self):
        return ag.clamp_group_level(getattr(self, 'athletes_group_level',
                                            ag.DEFAULT_GROUP_LEVEL))

    def _ribbon_group_threshold(self):
        return ag.level_threshold(self._ribbon_group_level())

    def _ribbon_set_group_level(self, level):
        """Новое положение ползунка: сохраняется в processing.yaml дня,
        лента перестраивается (имена и ✓/✗ не меняются)."""
        import day_athletes as da
        level = ag.clamp_group_level(level)
        if level == self._ribbon_group_level():
            return
        self.athletes_group_level = level
        folder = getattr(self, 'output_folder', None)
        if folder and os.path.isdir(folder):
            try:
                da.save_group_level(folder, level)
            except OSError as e:
                self.log(i18n.tr("Не удалось сохранить детализацию групп: {err}", err=e),
                         logging.WARNING)
        self.need_update_attempts = True

    def _render_group_level(self, head, n_groups):
        """Строка «Группы: крупнее ●──○──○──○──○ мельче · групп: N» в шапке
        ленты: клик по делению - другой порог группировки."""
        row = tk.Frame(head)
        row.pack(side=tk.LEFT, padx=(12, 2))
        tk.Label(row, text=i18n.tr("Группы: крупнее"), fg="#555555").pack(side=tk.LEFT)
        cur = self._ribbon_group_level()
        for i, thr in enumerate(ag.GROUP_LEVELS):
            if i:
                tk.Label(row, text="──", fg="#999999").pack(side=tk.LEFT)
            dot = tk.Label(row, text="●" if i == cur else "○", cursor='hand2',
                           fg="#1e88e5" if i == cur else "#777777",
                           font=('Arial', 12))
            dot.pack(side=tk.LEFT)
            dot.bind('<Button-1>', lambda e, lv=i: self._ribbon_set_group_level(lv))
            self._attach_tooltip(dot, i18n.tr("Порог похожести {thr:.2f}", thr=thr))
        tk.Label(row, text=i18n.tr("мельче · групп: {n}", n=n_groups),
                 fg="#555555").pack(side=tk.LEFT)
        self._attach_tooltip(row, i18n.tr(
            "Насколько крупно собирать попытки в группы.\n"
            "Крупнее - меньше групп, но чаще попадаются чужие попытки;\n"
            "мельче - группы чище, но один атлет дробится на несколько.\n"
            "Подтверждённые имена и отметки ✓/✗ при этом не меняются,\n"
            "разные подтверждённые атлеты в одну группу не попадают.\n"
            "Положение запоминается для этого дня."))

    def _ribbon_enabled(self):
        return bool((getattr(self, 'processing_params', None) or {})
                    .get('athletes_enabled', 0.0))

    def _ribbon_pending(self):
        """{ключ разметки: кандидат} ненарезанных разметок (порядок сетки)."""
        with self._candidates_lock:
            return {rm.cand_key(c['file'], c['start']): c
                    for c in self.candidates if c['status'] == 'pending'}

    def _ribbon_cards(self, pending):
        """Карточки ленты разметок: (основные, свёрнутые в «Остальные»).
        Заодно - карта «разметка -> карточка» для меток на плитках."""
        import day_athletes as da
        folder = self.output_folder
        lib = self._ribbon_library()
        selected = {k for k, c in pending.items() if c.get('selected')}
        self._ribbon_selected_at_render = selected

        def mtime(p):
            try:
                return os.path.getmtime(p)
            except OSError:
                return 0
        # кэш: лента и счётчик «На проверку» считают карточки в одном обновлении
        threshold = self._ribbon_group_threshold()
        key = (folder, threshold, tuple(pending), frozenset(selected),
               mtime(os.path.join(folder, 'candidate_profiles.npz')),
               mtime(da.day_file(folder)),
               mtime(os.path.join(lib.root, 'index.yaml')) if hasattr(lib, 'root') else 0,
               len(lib.athletes()))
        cache = getattr(self, '_ribbon_cards_cache', None)
        if cache and cache[0] == key:
            main, rest = cache[1]
            self._ribbon_by_id = {c['id']: c for c in main + rest}
            return main, rest
        profiles = self.attribution.load_candidate_profiles()
        if not any(k in profiles for k in pending):
            return [], []
        names = {k: a.get('name') for k, a in lib.athletes().items()}
        day = da.load_day(folder)
        cards = rm.build_cards(list(pending), profiles, day['attempts'],
                               lib.matching_banks(), names, selected=selected,
                               threshold=threshold, separate=day.get(rv.SEPARATE))
        main, rest = self._ribbon_present(cards, profiles, 'cands')
        rv.drop_ok_outliers(main + rest, day.get(rv.OUTLIERS_OK))
        self._ribbon_cards_cache = (key, (main, rest))
        return main, rest

    def _ribbon_present(self, cards, profiles, src):
        """Подача карточек: одиночки - в «Остальные», ближайшая группа,
        цвет группы, источник. -> (основные, свёрнутые)."""
        main, rest = rm.collapse_rest(cards)
        rm.nearest_groups(main + rest, profiles)
        rm.card_outliers(main + rest, profiles)
        rm.card_affinity(main + rest, profiles)
        rm.assign_colors(main + rest)
        for c in main + rest:
            c['src'] = src
        self._ribbon_by_id = {c['id']: c for c in main + rest}
        return main, rest

    def _ribbon_boat2_todo(self, pending):
        """Разметки с профилем текущей версии, но без цвета лодки «без воды»
        (скан до boat2) -> [(ключ, кандидат)]."""
        import track_profile
        profiles = self.attribution.load_candidate_profiles()
        return [(k, c) for k, c in pending.items() if k in profiles
                and profiles[k].get('version') == track_profile.PROFILE_VERSION
                and not track_profile.has_boat2(profiles[k])]

    def start_ribbon_boat2(self):
        if self.processing:
            return
        todo = self._ribbon_boat2_todo(self._ribbon_pending())
        if not todo:
            return
        self.processing = True
        self._progress_percent = 0.0
        self._lock_run_buttons()
        self._start_worker(lambda: self._ribbon_boat2_worker(todo))

    def _ribbon_boat2_worker(self, todo):
        import time

        import track_profile
        t0 = time.time()
        done = {}
        missing = set()
        try:
            self.log(i18n.tr("Цвет лодки: разметок {n}", n=len(todo)))
            model = None
            for i, (key, c) in enumerate(todo):
                if not self.processing:
                    self.log(i18n.tr("Цвет лодки: остановлено, {done} из {total}",
                                     done=i, total=len(todo)), logging.WARNING)
                    break
                self._progress_percent = 100.0 * i / len(todo)
                src = str(c['file'])
                if not os.path.exists(src):
                    if src not in missing:
                        missing.add(src)
                        self.log(i18n.tr("  {name}: исходника нет на диске - пропущен",
                                         name=src), logging.WARNING)
                    continue
                if model is None:
                    import attempts_v2
                    model = attempts_v2._get_model()
                b = track_profile.boat2_from_video(src, self.roi, model,
                                                   float(c['start']), float(c['end']))
                if b is not None:
                    done[key] = b
                if i % 20 == 19:
                    self.attribution.set_candidate_boat2(done)
            self.attribution.set_candidate_boat2(done)
            colored = sum(1 for b in done.values() if b[:-1].sum() > 0)
            self.log(i18n.tr("Цвет лодки посчитан за {sec:.0f}с: разметок {n}, "
                             "с цветом {k}", sec=time.time() - t0, n=len(done), k=colored))
        except Exception as e:
            self.log(i18n.tr("Ошибка расчёта цвета лодки: {err}", err=e), logging.ERROR)
        finally:
            self.processing = False
            self.need_update_attempts = True
            self.post_ui(lambda: self._after_worker_ui(False))

    def _ribbon_day_tag(self):
        return os.path.basename(os.path.normpath(self.output_folder))

    # === Отрисовка ===

    def _render_athletes_ribbon(self, next_row, max_cols):
        """Лента над разметками (ряд next_row сетки панели попыток).
        -> следующий свободный ряд."""
        self._ribbon_vars = []
        self._ribbon_count_label = None
        self._ribbon_member_map = {}
        if not self._ribbon_enabled() or not getattr(self, 'output_folder', None):
            return next_row
        pending = self._ribbon_pending()
        if not pending:
            return next_row
        try:
            main, rest = self._ribbon_cards(pending)
        except Exception as e:
            self.log(i18n.tr("Ошибка ленты атлетов: {err}", err=e), logging.WARNING)
            return next_row
        if not main and not rest:
            return next_row
        self._ribbon_pending_map = pending
        self._ribbon_member_map = rm.member_index(main + rest)

        box = tk.Frame(self.attempts_scrollable_frame)
        box.grid(row=next_row, column=0, columnspan=max_cols, sticky='w',
                 padx=5, pady=(12, 2))
        head = tk.Frame(box)
        head.pack(fill=tk.X)
        title = tk.Label(head, text=i18n.tr("—— Атлеты дня ({n}) ——", n=len(main)),
                         fg="#555555")
        title.pack(side=tk.LEFT)
        self._attach_tooltip(title, i18n.tr(
            "Разметки, сгруппированные по атлетам. Галочка группы отмечает\n"
            "все её разметки для «Нарезать»; клик по подписи - назвать атлета.\n"
            "Наведите на превью - крупно и другие попытки группы."))
        for text, value in ((i18n.tr("Выбрать все"), True), (i18n.tr("Снять все"), False)):
            tk.Button(head, text=text, bd=1,
                      command=lambda v=value: self._ribbon_select_all(v)).pack(side=tk.LEFT, padx=2)
        self._ribbon_count_label = tk.Label(head, fg="#555555")
        self._ribbon_count_label.pack(side=tk.LEFT, padx=10)
        self._render_group_level(head, len(main) + len(rest))
        colour = self._ribbon_boat2_todo(pending)
        if colour and not self.processing:
            btn = tk.Button(head, text=i18n.tr("Досчитать цвет лодок ({n})", n=len(colour)),
                            bd=1, command=self.start_ribbon_boat2)
            btn.pack(side=tk.LEFT, padx=2)
            self._attach_tooltip(btn, i18n.tr(
                "Разметки отсканированы до того, как приложение научилось\n"
                "различать цвет лодки без воды. Досчитать его - атлеты на\n"
                "лодках разного цвета реже попадут в одну группу.\n"
                "Видео дня должно быть доступно; ~2 с на разметку."))
        fcard = self.ribbon_filter_card()
        if fcard is not None:
            tk.Label(head, text=i18n.tr("Фильтр: {name}", name=self._ribbon_label_style(fcard)[0]),
                     fg=fcard.get('color') or '#555555',
                     font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=(10, 2))
            tk.Button(head, text=i18n.tr("← Все разметки"), bd=1,
                      command=lambda: self._ribbon_set_filter(None)).pack(side=tk.LEFT, padx=2)

        self._render_ribbon_grid(box, main, rest, max_cols)
        self._ribbon_refresh_checks()
        return next_row + 1

    def _render_ribbon_grid(self, parent, main, rest, max_cols):
        """Карточки + «Остальные (N)» в конце (клик - развернуть)."""
        grid = tk.Frame(parent)
        grid.pack(fill=tk.X)
        try:
            width = self.attempts_canvas.winfo_width()
        except Exception:
            width = 0
        per_row = max(1, (width - 20) // (CARD_W + 14)) if width > 1 else max(1, max_cols)
        shown = list(main)
        expanded = bool(rest) and getattr(self, '_ribbon_rest_open', False)
        if expanded:
            shown += rest
        i = 0
        for i, card in enumerate(shown):
            r, c = divmod(i, per_row)
            self._make_ribbon_card(grid, card, r, c)
        if rest:
            r, c = divmod(len(shown), per_row)
            text = i18n.tr("▴ Свернуть остальные ({n})", n=len(rest)) if expanded \
                else i18n.tr("▾ Остальные ({n})", n=len(rest))
            more = tk.Label(grid, text=text, fg='#1565c0', cursor='hand2',
                            font=('Arial', 10, 'underline'))
            more.grid(row=r, column=c, padx=8, pady=8, sticky='w')
            more.bind('<Button-1>', lambda e: self._ribbon_toggle_rest())
            self._attach_tooltip(more, i18n.tr(
                "Одиночные разметки без уверенного имени: короткие или\n"
                "нечёткие попытки, которые не сложились в группу."))
        # кропы: сначала представители карточек, затем кадры для наведения
        thumbs = [self._card_thumb(c)[1] for c in shown]
        thumbs += [self._member_thumb(c, m)[1] for c in shown
                   for m in [m for m in c['members'] if m != c['representative']][:4]]
        self._ensure_crops(thumbs)

    def _ribbon_toggle_rest(self):
        self._ribbon_rest_open = not getattr(self, '_ribbon_rest_open', False)
        self.update_attempt_thumbnails()

    def _ribbon_select_all(self, value):
        """«Выбрать все» / «Снять все»: отметки всех разметок для «Нарезать»."""
        self._select_all_pending(value)
        self._ribbon_refresh_checks()

    def _card_thumb(self, card):
        """-> (представитель: кандидат или имя клипа, путь превью | None)."""
        return self._member_thumb(card, card['representative'])

    def _member_thumb(self, card, key):
        if card.get('src') == 'clips':
            return key, os.path.join(self.output_folder, f"{os.path.splitext(key)[0]}.jpg")
        cand = (getattr(self, '_ribbon_pending_map', None) or {}).get(key)
        return cand, (cand.get('thumbnail') if cand else None)

    def _card_photo(self, thumb, w, h):
        """Фото карточки: кроп атлета, если уже посчитан, иначе весь кадр
        (кэш по пути, размеру и mtime)."""
        import athlete_crops as ac
        crop = ac.crop_path(self.output_folder, thumb)
        path = crop if os.path.exists(crop) else thumb
        cache = getattr(self, '_card_photo_cache', None)
        if cache is None:
            cache = self._card_photo_cache = {}
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            return None
        key = (path, w, h)
        hit = cache.get(key)
        if hit and hit[0] == mtime:
            return hit[1]
        photo = self._fit_photo(path, w, h)
        cache[key] = (mtime, photo)
        return photo

    def _ensure_crops(self, thumbs):
        """Фоновый расчёт кропов атлета для превью без кропа."""
        import athlete_crops as ac
        failed = getattr(self, '_crop_failed', None)
        if failed is None:
            failed = self._crop_failed = set()
        todo = [t for t in thumbs if t and os.path.exists(t) and t not in failed
                and not os.path.exists(ac.crop_path(self.output_folder, t))]
        if not todo or getattr(self, '_crops_running', False):
            return
        self._crops_running = True
        folder, roi = self.output_folder, getattr(self, 'roi', None)
        # рамка атлета попытки на кадре превью (новые сканы) - без YOLO
        boxes = {os.path.basename(c['thumbnail']): c['thumb_box']
                 for c in getattr(self, 'candidates', None) or []
                 if c.get('thumbnail') and c.get('thumb_box')}

        def work():
            made = 0
            try:
                for t in todo:
                    try:
                        box = boxes.get(os.path.basename(t))
                        if box is None and getattr(self, '_thumb_model', None) is None:
                            from splitter import load_yolo_model
                            self._thumb_model = load_yolo_model()
                        if ac.make_crop(t, ac.crop_path(folder, t),
                                        getattr(self, '_thumb_model', None), roi, box=box):
                            made += 1
                        else:
                            failed.add(t)
                    except Exception:
                        failed.add(t)
            except Exception as e:
                self.log(i18n.tr("Ошибка кропа атлета: {err}", err=e), logging.WARNING)
            finally:
                self._crops_running = False
                if made and folder == self.output_folder:
                    self.need_update_attempts = True
        threading.Thread(target=work, daemon=True).start()

    def _make_ribbon_card(self, parent, card, row, col):
        color = card.get('color') or '#999999'
        active = (not card.get('src') == 'clips'
                  and getattr(self, '_ribbon_filter', None) == card['id'])
        frame = tk.Frame(parent, bd=0, highlightthickness=6 if active else 3,
                         highlightbackground=color, highlightcolor=color)
        frame.grid(row=row, column=col, padx=4, pady=4, sticky='n')
        clips = card.get('src') == 'clips'
        rep, thumb = self._card_thumb(card)
        img_label = None
        if thumb and os.path.exists(thumb):
            try:
                photo = self._card_photo(thumb, CARD_W, CARD_H)
                img_label = tk.Label(frame, image=photo)
                img_label.image = photo
                img_label.pack()
            except Exception:
                img_label = None

        if card.get('confidence') is not None:
            self._confidence_bar(frame, card)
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
        if card.get('outliers'):
            warn = tk.Label(frame, text=i18n.tr("⚠ похоже, тут двое: {n}", n=len(card['outliers'])),
                            fg='#e65100', font=('Arial', 9, 'bold'), cursor='hand2')
            warn.pack()
            warn.bind('<Button-1>', lambda e, c=card: self._ribbon_split_ask(c))
            self._attach_tooltip(warn, i18n.tr(
                "Эти попытки не похожи на остальные попытки атлета - возможно, "
                "другой человек.\nКлик - посмотреть и отделить."))
        near = card.get('nearest')
        other = (getattr(self, '_ribbon_by_id', None) or {}).get(near[0]) if near else None
        if other is not None:
            near_lbl = tk.Label(frame, text=i18n.tr("≈ {name} · {pct:.0f}%",
                                                    name=self._ribbon_label_style(other)[0],
                                                    pct=near[1] * 100),
                                fg=other.get('color') or '#777777', font=('Arial', 8))
            near_lbl.pack()
            # ближайшая группа уже с именем - объединить одним кликом
            # (раздвоения одного атлета на несколько карточек)
            if other.get('athlete') and other.get('level') == rm.CONFIRMED \
                    and card.get('athlete') != other['athlete']:
                near_lbl.config(cursor='hand2', font=('Arial', 8, 'underline'))
                near_lbl.bind('<Button-1>', lambda e, c=card, o=other:
                              self._ribbon_assign(c, o['athlete'], o['name']))
                self._attach_tooltip(near_lbl, i18n.tr(
                    "Клик - это тоже {name}: объединить с этой группой", name=other['name']))

        name.bind('<Button-1>', lambda e, c=card: self._ribbon_menu(e, c))
        self._attach_tooltip(name, self._ribbon_tooltip(card))
        if img_label is not None:
            if clips:
                img_label.bind('<Button-1>', lambda e, c=card: self._ribbon_menu(e, c))
            else:
                # клик по превью - фильтр сетки разметок по этой группе
                img_label.bind('<Button-1>', lambda e, c=card: self._ribbon_set_filter(
                    None if getattr(self, '_ribbon_filter', None) == c['id'] else c['id']))
                img_label.config(cursor='hand2')
            self._attach_card_preview(img_label, card)
            if rep is not None:
                if clips:
                    img_label.bind('<Double-Button-1>', lambda e, n=rep: self.show_attempt_video(n))
                else:
                    img_label.bind('<Double-Button-1>', lambda e, c=rep: self.show_candidate_video(c))
        if not clips:
            self._ribbon_vars.append((card, var))

    def _attach_card_preview(self, widget, card):
        """Наведение на превью карточки: крупный кроп представителя и
        полоска из 4 других попыток группы."""
        tip = {'tw': None}

        def enter(_):
            if tip['tw']:
                return
            try:
                tw = tk.Toplevel(widget)
                tw.wm_overrideredirect(True)
                tw.withdraw()   # место - после того, как известен размер
                body = tk.Frame(tw, bg='#ffffe0', bd=1, relief='solid')
                body.pack()
                keep = []
                _rep, thumb = self._card_thumb(card)
                if thumb and os.path.exists(thumb):
                    big = self._card_photo(thumb, PREVIEW_W, PREVIEW_H)
                    keep.append(big)
                    tk.Label(body, image=big, bg='#ffffe0').pack(padx=3, pady=3)
                others = [m for m in card['members'] if m != card['representative']][:4]
                if others:
                    strip = tk.Frame(body, bg='#ffffe0')
                    strip.pack(padx=3, pady=(0, 3))
                    for m in others:
                        _o, t = self._member_thumb(card, m)
                        if t and os.path.exists(t):
                            ph = self._card_photo(t, STRIP_W, STRIP_H)
                            keep.append(ph)
                            tk.Label(strip, image=ph, bg='#ffffe0').pack(side=tk.LEFT, padx=1)
                tw._photos = keep
                place_popup(widget, tw, 'right')
                tip['tw'] = tw
                self._ensure_crops([self._member_thumb(card, m)[1] for m in others])
            except Exception:
                tip['tw'] = None

        def leave(_):
            if tip['tw']:
                tip['tw'].destroy()
                tip['tw'] = None

        widget.bind('<Enter>', enter)
        widget.bind('<Leave>', leave)

    def ribbon_mark(self, key):
        """Метка разметки на плитке сетки: (текст, цвет текста, шрифт, цвет
        группы) карточки ленты, к которой разметка относится; None - нет."""
        card = (getattr(self, '_ribbon_member_map', None) or {}).get(key)
        if card is None:
            return None
        text, fg, font = self._ribbon_label_style(card)
        return text, fg, font, card.get('color') or '#999999'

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
            checked = self._mix_check(card['members'], key, name, profiles,
                                      card.get('src') or 'cands')
            if checked is None:
                return
            members, exclude = checked
            if members != card['members']:
                card = dict(card, members=members)
            with self._ribbon_lock_obj():
                day = da.load_day(self.output_folder)
                if card['level'] == rm.CONFIRMED:
                    # переименование группы: прежнее подтверждение и его
                    # образцы снимаются
                    rm.reset(day, card['members'], lib, self._ribbon_day_tag())
                aid, created = rm.resolve_athlete(lib, key, name)
                added = rm.confirm(lib, day, self._ribbon_day_tag(), card['members'],
                                   profiles, aid, created, exclude=exclude)
                if clips:
                    self._clips_resuggest(day, profiles, lib)
                da.save_day(self.output_folder, day)
            self.log(i18n.tr("Атлет {name}: {n} разметок, образцов в библиотеку: {k}",
                             name=lib.name(aid), n=len(card['members']), k=added))
        except Exception as e:
            self.log(i18n.tr("Ошибка ленты атлетов: {err}", err=e), logging.ERROR)
        self.need_update_attempts = True
        if card.get('after'):
            card['after']()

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
        if card.get('after'):
            card['after']()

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
        threshold = self._ribbon_group_threshold()
        key = (folder, threshold, tuple(clips),
               mtime(os.path.join(folder, 'attempt_profiles.npz')),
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
        cards = rm.clip_cards(clips, profiles, day['attempts'], lib.matching_banks(), names,
                              separate=day.get(rv.SEPARATE), threshold=threshold)
        rm.card_outliers(cards, profiles)
        rv.drop_ok_outliers(cards, day.get(rv.OUTLIERS_OK))
        for c in cards:
            c['src'] = 'clips'
        self._clip_cards_cache = (key, cards)
        self._clip_profiles = profiles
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
        """Карточки групп клипов в панели попыток (вместо сетки); режим
        'review' - «На проверку» по группам (athletes_review.py)."""
        mode = getattr(self, '_clips_view', None)
        if mode == 'review':
            self._render_review_view(max_cols)
            return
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
        shown = [c for c in cards if c['level'] == 'none'] if mode == 'new' else cards
        main, rest = self._ribbon_present([dict(c) for c in shown],
                                          getattr(self, '_clip_profiles', {}), 'clips')
        title = i18n.tr("Новые люди: {n} групп — клик по подписи, чтобы назвать",
                        n=len(main)) if mode == 'new' \
            else i18n.tr("Группы дня: {n}", n=len(main))
        tk.Label(head, text=title, fg="#555555").pack(side=tk.LEFT, padx=10)
        other = 'all' if mode == 'new' else 'new'
        tk.Button(head, text=i18n.tr("Все группы") if other == 'all'
                  else i18n.tr("Только новые"),
                  command=lambda: self.open_clips_view(other)).pack(side=tk.LEFT)
        if cards:
            self._render_group_level(head, len(main) + len(rest))
        self._attach_tooltip(head, i18n.tr(
            "Нарезанные попытки дня, сгруппированные по похожести атлета.\n"
            "Клик по подписи - назвать группу; двойной клик по превью - видео.\n"
            "После имени остальные попытки подписываются заново."))
        if not shown:
            tk.Label(frame, text=i18n.tr("Групп нет: сначала «Определить атлетов»")
                     if not cards else i18n.tr("Все группы названы или узнаны"),
                     fg='#888888').grid(row=1, column=0, columnspan=max_cols, pady=20)
            return
        box = tk.Frame(frame)
        box.grid(row=1, column=0, columnspan=max_cols, sticky='w', padx=5)
        self._render_ribbon_grid(box, main, rest, max_cols)

    # === Одна попытка: метка разметки и плеер ===

    def _single_card(self, key, src):
        """Карточка из одной попытки (разметка 'cands' или клип 'clips')
        для того же меню имён, что у карточек ленты."""
        import tiles_model as tm
        lib = self._ribbon_library()
        day = self._load_day_athletes()
        cur = tm.entry(day['attempts'], key, lib.canonical) or {}
        if cur.get('status') == rm.CONFIRMED:
            level = rm.CONFIRMED
        elif cur.get('athlete'):
            level = cur.get('level') or 'auto'
        else:
            level = 'none'
        profiles = self._load_profile_store() if src == 'clips' \
            else self.attribution.load_candidate_profiles()
        banks = lib.matching_banks()
        cands = [(k, self._athlete_name(k, banks), s)
                 for k, s in tm.attempt_candidates(profiles.get(key), banks)]
        aid = cur.get('athlete')
        return {'id': f'one:{key}', 'members': [key], 'representative': key,
                'athlete': aid, 'level': level,
                'name': self._athlete_name(aid) if aid else None, 'number': None,
                'score': cur.get('sim'), 'candidates': cands, 'similar_to': None,
                'maybe': None, 'src': src}

    def _single_menu(self, event, key, src, after=None):
        card = self._single_card(key, src)
        card['after'] = after
        self._ribbon_menu(event, card)

    def player_athlete_control(self, parent, key, src, on_open=None):
        """Ярлык атлета попытки в плеере (клик - меню имён). -> (frame,
        refresh) или (None, None), если атлеты выключены."""
        if not self._athletes_on() or not key:
            return None, None
        frame = tk.Frame(parent)
        label = tk.Label(frame, cursor='hand2')
        label.pack(side=tk.LEFT)

        def refresh():
            try:
                card = self._single_card(key, src)
            except Exception:
                return
            if card['level'] == 'none':
                text, fg, font = i18n.tr("+ атлет"), '#1565c0', ('Arial', 10)
            else:
                text, fg, font = self._ribbon_label_style(card)
            if label.winfo_exists():
                label.config(text=f"👤 {text}", fg=fg, font=font)

        def click(e):
            if on_open:
                on_open()
            self._single_menu(e, key, src, after=refresh)
        label.bind('<Button-1>', click)
        self._attach_tooltip(label, i18n.tr("Атлет попытки: клик - подтвердить или сменить"))
        refresh()
        return frame, refresh

    # === «Похоже, тут двое»: выбросы группы ===

    def _outlier_text(self, own, other_name, sim):
        text = i18n.tr("Не похожа на остальные попытки атлета ({pct:.0f}%)", pct=own * 100)
        if other_name:
            text += "\n" + i18n.tr("похожа на «{name}» на {pct:.0f}%",
                                    name=other_name, pct=sim * 100)
        return text

    def _card_display_name(self, card_id):
        c = (getattr(self, '_ribbon_by_id', None) or {}).get(card_id)
        return self._ribbon_label_style(c)[0] if c is not None else None

    def ribbon_warning(self, key):
        """Пояснение «⚠» для разметки - выброса подтверждённой карточки;
        None - не выброс."""
        card = (getattr(self, '_ribbon_member_map', None) or {}).get(key)
        o = (card or {}).get('outliers', {}).get(key)
        if not o:
            return None
        return self._outlier_text(o[0], self._card_display_name(o[1]), o[2])

    def clip_warning(self, key):
        """То же для нарезанного клипа (по группам клипов дня)."""
        try:
            cards = self._clip_cards()
        except Exception:
            return None
        by_id = {c['id']: c for c in cards}
        for c in cards:
            o = (c.get('outliers') or {}).get(key)
            if o:
                other = by_id.get(o[1])
                name = self._ribbon_label_style(other)[0] if other else None
                return self._outlier_text(o[0], name, o[2])
        return None

    def _mix_check(self, members, key, name, profiles, src):
        """Перед подтверждением: не окажется ли среди попыток атлета
        (уже подтверждённые за день + эти) кто-то другой. -> (подтверждаемые
        попытки, исключаемые из образцов) или None - отмена."""
        lib = self._ribbon_library()
        day = self._load_day_athletes()
        target = lib.canonical(key) if key else None
        by_athlete = {}
        for k, a in day['attempts'].items():
            if a.get('status') == rm.CONFIRMED and a.get('athlete') and k not in members:
                by_athlete.setdefault(lib.canonical(a['athlete']), []).append(k)
        existing = by_athlete.pop(target, []) if target else []
        others = {self._athlete_name(aid): ks for aid, ks in by_athlete.items()}
        out = rm.outliers(profiles, existing + list(members), others)
        flagged = [m for m in members if m in out]
        if not flagged:
            return list(members), []
        choice = self._mix_dialog(
            i18n.tr("Похоже, среди попыток «{name}» есть другой человек: "
                    "эти попытки не похожи на остальные.", name=name),
            flagged, {m: out[m] for m in flagged}, src,
            [('all', i18n.tr("Подтвердить всё равно")),
             ('without', i18n.tr("Подтвердить без них"))
             if len(flagged) < len(members) else None,
             (None, i18n.tr("Отмена"))])
        if choice == 'all':
            return list(members), flagged     # подтвердить, но не в образцы
        if choice == 'without':
            return [m for m in members if m not in flagged], []
        return None

    def _ribbon_split_ask(self, card):
        out = {m: (o[0], self._card_display_name(o[1]), o[2])
               for m, o in (card.get('outliers') or {}).items()}
        if not out:
            return
        choice = self._mix_dialog(
            i18n.tr("Похоже, среди попыток «{name}» есть другой человек: "
                    "эти попытки не похожи на остальные.", name=card['name']),
            list(out), out, card.get('src') or 'cands',
            [('split', i18n.tr("Отделить")), (None, i18n.tr("Отмена"))])
        if choice == 'split':
            self._ribbon_reset(dict(card, members=list(out)))

    def _mix_dialog(self, message, keys, info, src, buttons):
        """Окно с превью подозрительных попыток и кнопками. -> выбранное
        значение кнопки (None - отмена/закрытие)."""
        top = tk.Toplevel(self.root)
        top.title(i18n.tr("Похоже, тут двое"))
        top.transient(self.root)
        tk.Label(top, text=message, wraplength=560, justify='left').pack(padx=10, pady=(10, 6))
        strip = tk.Frame(top)
        strip.pack(padx=10)
        keep = []
        fake = {'src': src}
        for i, k in enumerate(keys[:8]):
            cell = tk.Frame(strip)
            cell.grid(row=i // 4, column=i % 4, padx=3, pady=3, sticky='n')
            _o, thumb = self._member_thumb(fake, k)
            if thumb and os.path.exists(thumb):
                try:
                    ph = self._card_photo(thumb, CARD_W, CARD_H)
                    keep.append(ph)
                    tk.Label(cell, image=ph).pack()
                except Exception:
                    pass
            own, other, sim = info[k]
            tk.Label(cell, text=self._outlier_text(own, other, sim), font=('Arial', 8),
                     fg='#e65100', wraplength=CARD_W, justify='left').pack()
        if len(keys) > 8:
            tk.Label(top, text=i18n.tr("…и ещё {n}", n=len(keys) - 8)).pack()
        top._photos = keep
        self._ensure_crops([self._member_thumb(fake, k)[1] for k in keys[:8]])
        res = {'v': None}
        bar = tk.Frame(top)
        bar.pack(pady=10)
        for b in buttons:
            if b is None:
                continue
            val, text = b

            def press(v=val):
                res['v'] = v
                top.destroy()
            tk.Button(bar, text=text, command=press).pack(side=tk.LEFT, padx=4)
        top.bind('<Escape>', lambda e: top.destroy())
        top.grab_set()
        self.root.wait_window(top)
        return res['v']

    # === Карточка как фильтр: что стоит за догадкой ===

    def _confidence_bar(self, frame, card):
        """Полоса под превью: зелёная часть - доля попыток, уверенно
        похожих на группу, оранжевая - сомнительные."""
        conf = card['confidence']
        bar = tk.Canvas(frame, width=CARD_W, height=6, highlightthickness=0, bg='#ff9800')
        bar.create_rectangle(0, 0, int(CARD_W * conf), 6, fill='#43a047', width=0)
        bar.pack()
        n = len(card.get('affinity') or {})
        ok = sum(1 for v in (card.get('affinity') or {}).values() if v >= rm.AFFINITY_OK)
        self._attach_tooltip(bar, i18n.tr(
            "Уверенно похожи на группу: {ok} из {n}.\n"
            "Клик по превью - показать разметки группы, сомнительные первыми.",
            ok=ok, n=n))

    def _ribbon_set_filter(self, card_id):
        self._ribbon_filter = card_id
        self.need_update_attempts = True

    def ribbon_filter_card(self):
        """Карточка, по которой отфильтрована сетка разметок, или None."""
        cid = getattr(self, '_ribbon_filter', None)
        if cid is None:
            return None
        card = (getattr(self, '_ribbon_by_id', None) or {}).get(cid)
        if card is None or card.get('src') == 'clips':
            return None
        return card

    def ribbon_filter_keys(self):
        card = self.ribbon_filter_card()
        return rm.filter_order(card) if card is not None else None

    def ribbon_tile_check(self, frame, key):
        """Под плиткой разметки в режиме фильтра: похожесть на группу и
        быстрые «✓ это он» / «✗ не он»."""
        card = self.ribbon_filter_card()
        if card is None or key not in card['members']:
            return
        aff = (card.get('affinity') or {}).get(key)
        row = tk.Frame(frame)
        row.pack()
        if aff is not None:
            good = aff >= rm.AFFINITY_OK
            tk.Label(row, text=i18n.tr("≈ группа {pct:.0f}%", pct=aff * 100),
                     fg='#2e7d32' if good else '#e65100',
                     font=('Arial', 9, 'bold' if not good else 'normal')).pack(side=tk.LEFT, padx=2)
        name = card.get('name')
        if card.get('athlete') and card['level'] != rm.CONFIRMED:
            yes = tk.Label(row, text=i18n.tr("✓ это {name}", name=name), fg='#1b5e20',
                           cursor='hand2', font=('Arial', 9))
            yes.pack(side=tk.LEFT, padx=2)
            yes.bind('<Button-1>', lambda e: self._ribbon_this_is(key, card))
        no = tk.Label(row, text=i18n.tr("✗ не он"), fg='#c62828', cursor='hand2',
                      font=('Arial', 9))
        no.pack(side=tk.LEFT, padx=2)
        no.bind('<Button-1>', lambda e: self._ribbon_not_him(key, card))
        self._attach_tooltip(no, i18n.tr(
            "Убрать разметку из этой группы: подтверждение снимается,\n"
            "разметка становится отдельной карточкой."))

    def _ribbon_this_is(self, key, card):
        one = self._single_card(key, 'cands')
        self._ribbon_assign(one, card['athlete'], card['name'])

    def _ribbon_not_him(self, key, card):
        """«✗ не он»: разметка уходит из группы - снимается подтверждение
        (и её образец), в группы она больше не сливается."""
        import day_athletes as da
        try:
            lib = self._ribbon_library()
            with self._ribbon_lock_obj():
                day = da.load_day(self.output_folder)
                if (day['attempts'].get(key) or {}).get('status') == rm.CONFIRMED:
                    rm.reset(day, [key], lib, self._ribbon_day_tag())
                sep = day.setdefault('separate', [])
                if key not in sep:
                    sep.append(key)
                da.save_day(self.output_folder, day)
            self.log(i18n.tr("Разметка {key} убрана из группы «{name}»", key=key,
                             name=self._ribbon_label_style(card)[0]))
        except Exception as e:
            self.log(i18n.tr("Ошибка ленты атлетов: {err}", err=e), logging.ERROR)
        self.need_update_attempts = True
