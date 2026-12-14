"""Окно «Атлеты…» (линия 2.x): библиотека атлетов на этом компьютере -
список (имя, «это я», образцов, последний раз виден), переименовать,
объединить двух, «Забыть», «Это я». Банки (импорт/экспорт) - позже.
Логика - athlete_library / tiles_model."""

import logging
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import i18n
import tiles_model as tm


class AthletesWindow:
    def __init__(self, app):
        self.app = app
        self.lib = app._ribbon_library()
        self.top = tk.Toplevel(app.root)
        self.top.title(i18n.tr("Атлеты"))
        self.top.geometry("620x420")
        cols = ('name', 'me', 'samples', 'seen')
        self.tree = ttk.Treeview(self.top, columns=cols, show='headings',
                                 selectmode='extended')
        for c, text, w in (('name', i18n.tr("Имя"), 240), ('me', i18n.tr("Это я"), 60),
                           ('samples', i18n.tr("Образцов"), 80),
                           ('seen', i18n.tr("Последний раз"), 160)):
            self.tree.heading(c, text=text)
            self.tree.column(c, width=w, anchor=tk.W)
        self.tree.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        self.tree.bind('<Double-Button-1>', lambda e: self.rename())
        bar = tk.Frame(self.top)
        bar.pack(fill=tk.X, padx=6, pady=(0, 6))
        for text, cmd in ((i18n.tr("Переименовать"), self.rename),
                          (i18n.tr("Объединить"), self.merge),
                          (i18n.tr("Это я"), self.toggle_me),
                          (i18n.tr("Забыть"), self.forget)):
            tk.Button(bar, text=text, command=cmd).pack(side=tk.LEFT, padx=2)
        tk.Label(bar, text=i18n.tr("Хранится только на этом компьютере"),
                 fg='#777777').pack(side=tk.RIGHT)
        self.refresh()

    def refresh(self):
        self.rows = {r[0]: r for r in tm.library_rows(self.lib)}
        self.tree.delete(*self.tree.get_children())
        for aid, name, me, n, seen in self.rows.values():
            self.tree.insert('', tk.END, iid=aid,
                             values=(name, "★" if me else "", n, seen.replace('T', ' ')))

    def _changed(self):
        self.refresh()
        self.app.need_update_attempts = True

    def _selected(self):
        return list(self.tree.selection())

    def _need(self, n):
        sel = self._selected()
        if len(sel) != n:
            messagebox.showinfo(i18n.tr("Атлеты"),
                                i18n.tr("Выберите атлетов в списке: {n}", n=n),
                                parent=self.top)
            return None
        return sel

    def rename(self):
        sel = self._need(1)
        if not sel:
            return
        aid = sel[0]
        name = simpledialog.askstring(i18n.tr("Переименовать"), i18n.tr("Имя атлета:"),
                                      initialvalue=self.lib.name(aid), parent=self.top)
        if name and name.strip():
            self.lib.rename(aid, name.strip())
            self._changed()

    def merge(self):
        sel = self._need(2)
        if not sel:
            return
        keep, other = tm.merge_order(self.rows, sel[0], sel[1])
        if not messagebox.askyesno(
                i18n.tr("Объединить"),
                i18n.tr("Это один человек: «{other}» станет «{keep}».\n"
                        "Образцы и подписи во всех днях перейдут к «{keep}».",
                        other=self.lib.name(other), keep=self.lib.name(keep)),
                parent=self.top):
            return
        self.lib.merge(keep, other)
        self._changed()

    def toggle_me(self):
        sel = self._need(1)
        if not sel:
            return
        self.lib.set_me(None if self.rows[sel[0]][2] else sel[0])
        self._changed()

    def forget(self):
        sel = self._need(1)
        if not sel:
            return
        aid = sel[0]
        name = self.lib.name(aid)
        if not messagebox.askyesno(
                i18n.tr("Забыть"),
                i18n.tr("Забыть атлета «{name}»? Его образцы удалятся с этого "
                        "компьютера, подписи в днях станут пустыми.", name=name),
                parent=self.top):
            return
        app = self.app
        if getattr(app, 'output_folder', None) and messagebox.askyesno(
                i18n.tr("Забыть"),
                i18n.tr("Убрать подписи «{name}» в текущем дне сразу?", name=name),
                parent=self.top):
            import day_athletes as da
            try:
                with app._day_lock():
                    day = da.load_day(app.output_folder)
                    if tm.drop_athlete(day, aid):
                        da.save_day(app.output_folder, day)
            except Exception as e:
                app.log(i18n.tr("Ошибка подписи атлета: {err}", err=e), logging.WARNING)
        self.lib.forget(aid)
        self._changed()
