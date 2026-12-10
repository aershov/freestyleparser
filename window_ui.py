"""Оформление окна: сворачиваемые панели (кнопка «−/+» в шапке), справка
(«?» в шапке блока, HTML-справка в браузере на языке интерфейса),
показ/скрытие панели «Логи», всплывающие подсказки и единый обработчик
колеса мыши/тачпада для скроллируемых панелей. Вынесено из app.py без
изменения поведения.

Методы приложения - в WindowUiMixin (FreestyleParserApp наследует его).
Mixin опирается на атрибуты приложения: root, _app_folder, main_frame/
top_frame, frame_logs_wrap/logs_btn (панель логов), скроллируемые канвасы
left_canvas/attempts_canvas/athletes_canvas/segments_canvas.
"""

import os
import pathlib
import subprocess
import sys
import tkinter as tk
import traceback
from tkinter import messagebox

import i18n


class WindowUiMixin:
    """Сворачивание панелей, справка, логи, подсказки, колесо мыши
    (см. docstring модуля)."""

    # === Сворачиваемые панели и справка ===

    def _make_collapsible(self, frame):
        """Схлопывание панели: узкая шапка-строка с маленькой кнопкой
        '-/+' (тонкий бордер) в правом углу; шапка видна и в свернутом
        виде. На Tk 9 pack_forget не пересчитывает высоту контейнера,
        поэтому при сворачивании фиксируем высоту."""
        frame._collapse_info = {}
        header = tk.Frame(frame)
        frame._collapse_header = header
        kids = frame.winfo_children()
        if kids:
            header.pack(side=tk.TOP, fill=tk.X, before=kids[0])
        else:
            header.pack(side=tk.TOP, fill=tk.X)
        btn = tk.Label(header, text='−', cursor='hand2',
                       font=('Arial', 10, 'bold'), padx=5, pady=0,
                       bd=1, relief='solid', bg='#f0f0f0')
        btn.pack(side=tk.RIGHT, padx=3, pady=1)

        def toggle(_=None):
            frame._open = not getattr(frame, '_open', True)
            btn.config(text='−' if frame._open else '+')
            for w in frame.winfo_children():
                if w is header:
                    continue
                if frame._open:
                    info = frame._collapse_info.get(w)
                    if info:
                        try:
                            w.pack(**info)
                        except tk.TclError:
                            pass
                else:
                    if w not in frame._collapse_info:
                        try:
                            frame._collapse_info[w] = w.pack_info()
                        except tk.TclError:
                            pass
                    w.pack_forget()
            if frame._open:
                frame.pack_propagate(True)
                frame.configure(height=0)
            else:
                frame.pack_propagate(False)
                frame.configure(height=30)
                # фоновые апдейты могут перепаковать детей - повторно скрываем
                frame.winfo_toplevel().after_idle(rehide)

        def rehide():
            if not getattr(frame, '_open', True):
                for w in frame.winfo_children():
                    if w is not header and w.winfo_ismapped():
                        w.pack_forget()

        btn.bind('<Button-1>', toggle)
        frame._collapse_btn = btn
        frame._collapse_toggle = toggle
        return toggle

    def _open_help(self, anchor=None):
        """Открывает HTML-справку в браузере на языке интерфейса
        (docs/help.html - ru, docs/help.en.html - en; в PyInstaller - из
        распакованного бандла). anchor - id раздела (#files, #params, ...).
        macOS отдаёт браузеру file://-URL без query/fragment, поэтому для
        якоря копируем справку во временный файл, вшивая в неё автоскролл
        к разделу; без якоря открываем оригинал как есть."""
        import webbrowser
        base = getattr(sys, '_MEIPASS', None) or os.path.dirname(
            os.path.abspath(__file__))
        # справка на языке интерфейса: help.<lang>.html, fallback - ru
        lang = i18n.get_language()
        help_path = os.path.join(base, 'docs', f'help.{lang}.html')
        if not os.path.exists(help_path):
            help_path = os.path.join(base, 'docs', 'help.html')
        if not os.path.exists(help_path):
            messagebox.showinfo(i18n.tr("Справка"),
                                i18n.tr("Файл справки не найден: {path}", path=help_path))
            return
        open_path = help_path
        if anchor:
            try:
                import tempfile
                with open(help_path, encoding='utf-8') as f:
                    html = f.read()
                inject = (
                    '<script>window.addEventListener("load",function(){'
                    'var e=document.getElementById("' + anchor + '");'
                    'if(e){e.scrollIntoView();}});</script>')
                html = html.replace('</body>', inject + '</body>')
                fd, tmp = tempfile.mkstemp(suffix='.html', prefix='fshelp_')
                with os.fdopen(fd, 'w', encoding='utf-8') as f:
                    f.write(html)
                open_path = tmp
            except Exception:
                open_path = help_path   # не смогли - открываем без якоря
        # file://-URL: Windows-путь с backslash и кириллицей требует
        # правильного процентного кодирования
        uri = pathlib.Path(open_path).as_uri()
        if sys.platform == 'darwin':
            # webbrowser/open() на macOS не активирует браузер надёжно;
            # 'open location' - штатный URL-путь; Popen не ждёт -
            # фокус остаётся в браузере, а не возвращается в приложение
            try:
                subprocess.Popen(['osascript', '-e', f'open location "{uri}"'])
                return
            except Exception:
                pass
        try:
            webbrowser.open(uri)
        except Exception:
            webbrowser.open('file:///' + open_path.replace('\\', '/'))

    def _add_help_badge(self, frame, anchor, tooltip=None):
        """Кнопка '?' в шапке блока: открывает справку на разделе anchor
        (позиция - слева от кнопки схлопывания '-/+', как у 'Настроек')"""
        badge = tk.Label(frame, text='?', cursor='hand2',
                         font=('Arial', 10, 'bold'), padx=5, pady=0,
                         bd=1, relief='solid', fg='#0b57d0',
                         bg='#f0f0f0')
        badge.place(relx=1.0, x=-36, y=2, anchor='ne')
        badge.bind('<Button-1>', lambda e: self._open_help(anchor))
        if tooltip:
            self._attach_tooltip(badge, tooltip)
        return badge

    # === Всплывающие подсказки ===

    def _attach_tooltip(self, widget, text):
        """Простой всплывающий хинт при наведении"""
        tip = {'tw': None}

        def enter(_):
            if tip['tw']:
                return
            # tr() возвращает TrStr (ключ+аргументы): переводим в момент
            # наведения - тултипы следуют за сменой языка в рантайме
            shown = i18n.tr(text.key, **text.args) if isinstance(text, i18n.TrStr) else text
            tw = tk.Toplevel(widget)
            tw.wm_overrideredirect(True)
            tw.wm_geometry(f"+{widget.winfo_rootx() + 12}+"
                           f"{widget.winfo_rooty() + widget.winfo_height() + 4}")
            tk.Label(tw, text=shown, bg="#ffffe0", relief="solid", borderwidth=1,
                     justify=tk.LEFT, font=('Arial', 9)).pack()
            tip['tw'] = tw

        def leave(_):
            if tip['tw']:
                tip['tw'].destroy()
                tip['tw'] = None

        widget.bind('<Enter>', enter)
        widget.bind('<Leave>', leave)

    def _bind_tooltip(self, widget, text):
        """Простой tooltip при наведении."""
        tip_win = {'w': None}

        def enter(_):
            if tip_win['w']:
                return
            x = widget.winfo_rootx() + 10
            y = widget.winfo_rooty() + widget.winfo_height() + 5
            w = tk.Toplevel(widget)
            w.wm_overrideredirect(True)
            w.wm_geometry(f"+{x}+{y}")
            tk.Label(w, text=text, bg='#ffffe0', relief=tk.SOLID, bd=1,
                     font=('Arial', 9), justify=tk.LEFT).pack()
            tip_win['w'] = w

        def leave(_):
            if tip_win['w']:
                tip_win['w'].destroy()
                tip_win['w'] = None

        widget.bind('<Enter>', enter)
        widget.bind('<Leave>', leave)

    # === Панель «Логи» ===

    def _toggle_logs(self):
        """Показать/скрыть панель логов (скрываем pane PanedWindow)"""
        if getattr(self, '_logs_visible', False):
            self.main_frame.paneconfigure(self.frame_logs_wrap, hide=True)
            self.logs_btn.config(text=i18n.tr('▸ Логи'))
            self._logs_visible = False
        else:
            # Tk 9 не перераспределяет pane по reqsize - пересоздаём pane
            # и жёстко фиксируем сайфш: верхняя панель занимает всё, кроме
            # 1/6 высоты окна (панель логов = 1/6 экрана приложения)
            total = self.root.winfo_height()
            h = max(120, int(total / 6))
            self.main_frame.forget(self.frame_logs_wrap)
            self.main_frame.add(self.frame_logs_wrap, height=h, minsize=80,
                                stretch='never')

            def _assert_height():
                try:
                    # Классический PanedWindow при пере-добавлении pane
                    # НЕ растягивает панели - остаётся пустое место.
                    # Явно задаём высоты обеим панелям.
                    self.main_frame.paneconfigure(self.top_frame,
                                                  height=total - h - 6)
                    self.main_frame.paneconfigure(self.frame_logs_wrap,
                                                  height=h)
                except tk.TclError:
                    pass
            self.root.after(30, _assert_height)
            self.root.after(200, _assert_height)
            self.logs_btn.config(text=i18n.tr('▾ Логи'))
            self._logs_visible = True
        self.logs_btn.lift()

    # === Колесо мыши / тачпад ===

    def _wheel_target(self, widget):
        """Скроллируемый канвас, в котором находится виджет (по цепочке
        родителей), или None"""
        targets = (self.left_canvas, self.attempts_canvas,
                   self.athletes_canvas, self.segments_canvas)
        w = widget
        while w is not None:
            if w in targets:
                return w
            w = getattr(w, 'master', None)
        return None

    def _setup_wheel_scrolling(self):
        """Один глобальный обработчик колеса: скроллит тот канвас, над которым
        курсор - включая дочерние виджеты панелей (Enter/Leave на канвасе не
        ловил: переход на ребёнок давал Leave и отключал скролл)."""
        debug = bool(os.environ.get('FREESTYLE_WHEEL_DEBUG'))
        dbg_log = os.path.join(self._app_folder, 'wheel_debug.log')

        def dbg(msg):
            if debug:
                try:
                    with open(dbg_log, 'a', encoding='utf-8') as f:
                        f.write(msg + '\n')
                except OSError:
                    pass

        def on_wheel(e):
            try:
                cls = e.widget.winfo_class()
                dbg(f"wheel cls={cls} delta={e.delta!r} w={e.widget} "
                    f"target={self._wheel_target(e.widget)}")
                if cls in ('Listbox', 'Text'):
                    return  # виджет скроллится сам
                canvas = self._wheel_target(e.widget)
                if canvas is not None:
                    canvas.yview_scroll(-1 if getattr(e, 'delta', 0) > 0 else 1,
                                        'units')
            except tk.TclError:
                pass
            except Exception:
                dbg('wheel handler error: ' + traceback.format_exc())

        pend = {'canvas': None, 'dy': 0, 'after_id': None}

        def on_touchpad_scroll(e):
            # Tk 9 на macOS: тачпад/тачпад-жесты мыши дают <TouchpadScroll>,
            # а не <MouseWheel>. Дельта упакована как (dX << 16) | (dY & 0xffff),
            # dY - малые точные значения (±1..±30); направление инвертировано
            # (см. tk::PreciseScrollDeltas в Tk 9).
            # Ивенты идут с частотой тачпада (~120 Гц) - перерисовка канваса
            # на каждый дёргает; накапливаем и применяем раз в ~16 мс.
            try:
                cls = e.widget.winfo_class()
                if cls in ('Listbox', 'Text', 'Scrollbar', 'TScrollbar'):
                    return  # скроллятся сами / нативная обработка
                canvas = self._wheel_target(e.widget)
                if canvas is None:
                    return
                raw = int(getattr(e, 'delta', 0) or 0)
                low = raw & 0xffff
                dy = low if low < 0x8000 else low - 0x10000
                if not dy:
                    return
                pend['canvas'] = canvas
                pend['dy'] += dy
                if pend['after_id'] is None:
                    pend['after_id'] = self.root.after(16, _flush_touchpad)
            except tk.TclError:
                pass
            except Exception:
                dbg('touchpad handler error: ' + traceback.format_exc())

        def _flush_touchpad():
            pend['after_id'] = None
            canvas, dy = pend['canvas'], pend['dy']
            pend['dy'] = 0
            if canvas is None or not dy:
                return
            try:
                # у canvas yview scroll не умеет pixels - скроллим
                # через moveto (как tk::ScrollByPixels в Tk 9)
                frac = canvas.yview()[0]
                h = canvas.winfo_height() or 1
                # скорость прокрутки - половина нативной (по отзыву)
                canvas.yview_moveto(frac - dy / h / 2)
            except tk.TclError:
                pass

        def on_wheel_x11(e):
            try:
                canvas = self._wheel_target(e.widget)
                if canvas is not None:
                    canvas.yview_scroll(-1 if e.num == 4 else 1, 'units')
            except tk.TclError:
                pass
        self.root.bind_all('<MouseWheel>', on_wheel)
        # TouchpadScroll - тип события Tk 9 (macOS CI-сборка собрана на Tk 8.6,
        # там его нет) - bind падал с "bad event type or keysym"
        try:
            self.root.bind_all('<TouchpadScroll>', on_touchpad_scroll)
        except tk.TclError:
            pass
        self.root.bind_all('<Button-4>', on_wheel_x11)
        self.root.bind_all('<Button-5>', on_wheel_x11)
