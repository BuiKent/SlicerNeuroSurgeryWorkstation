"""Vietnamese / English text for the workstation's own panels.

The Vietnamese text written in the code is the lookup key and English is its translation,
as in the web app's i18n. Only what the panels show is translated: node and segment names
("U não 3D", "Xương sọ (MRI)") are data keys shared by scripts 00..03 and saved scenes, so
they stay as they are.

Two ways a text reaches the screen in English:
- translate_tree() walks a panel's widgets (labels, buttons, section headers, combo items,
  table headers, tooltips) and swaps each text for its translation, remembering the
  Vietnamese so the panel can switch back without being rebuilt;
- status lines and captions set later call tr() where they are written.

Language: TRAM3D_LANG ("vi"/"en"), else the choice saved from the panel, else Slicer's own
interface language (vi_VN gives Vietnamese), else English.
"""

import os
import re

from .ui_text_en import EN, EN_CONTEXT, EN_PATTERNS

SETTING_KEY = "TramUNao/language"
ENV_KEY = "TRAM3D_LANG"
SKIP_PROPERTY = "trSkip"
SKIP_CELLS_PROPERTY = "trSkipCells"
CONTEXT_PROPERTY = "trContext"
FMT_TOKEN_PROPERTY = "trFmtToken"
# Pieces a composed status line is split at before each piece is looked up.
SEPARATORS = ("\n", " · ", " — ", " | ", "; ")

_VI_LETTERS = frozenset(
    "ăâđêôơư"
    "àáạảãằắặẳẵầấậẩẫ"
    "èéẹẻẽềếệểễ"
    "ìíịỉĩ"
    "òóọỏõồốộổỗờớợởỡ"
    "ùúụủũừứựửữ"
    "ỳýỵỷỹ")

_chosen = None
_roots = []
_fmt_specs = {}
_fmt_seq = 0


class Translatable:
    """Wrap a dynamic value that SHOULD be translated inside tr_fmt() / set_text().

    Plain strings passed to tr_fmt() (filenames, paths, DICOM series names, OS errors) are
    kept verbatim; only values wrapped in T(...) are translated when rendering English.
    """

    def __init__(self, value, context=None, separator=", "):
        self.value = value
        self.context = context
        self.separator = separator

    def render(self, lang):
        if isinstance(self.value, (list, tuple)):
            return self.separator.join(tr(str(item), lang=lang, context=self.context) for item in self.value)
        return tr(str(self.value), lang=lang, context=self.context)


T = Translatable


def has_vietnamese(text):
    """True when the text carries a Vietnamese letter (what an English panel must not show)."""
    return any(ch in _VI_LETTERS for ch in str(text or "").lower())


def translatable(text, context=None):
    """Vietnamese letters, or an unaccented Vietnamese word the dictionary knows ("Xanh")."""
    text = str(text or "")
    stripped = text.strip()
    return has_vietnamese(text) or stripped in EN or (context is not None and (context, stripped) in EN_CONTEXT)


# A pattern's variable part stays inside one line, sentence and list item when groups are
# translated recursively: otherwise "AI xong sau {} s: {}." swallowed later sentences.
# For raw-data patterns (translate_groups=False), filenames/paths may contain ". " or " | ".
_GROUP = r"((?:(?!\n|\.\s| \| | · ).)+?)"
_RAW_GROUP = r"([^\n]+?)"


def _compile(template, translate_groups=True):
    pieces = template.split("{}")
    slot = _GROUP if translate_groups else _RAW_GROUP
    return re.compile(slot.join(re.escape(p) for p in pieces) + r"\Z")


def _unpack_pattern(entry):
    if len(entry) == 2:
        return entry[0], entry[1], True
    return entry[0], entry[1], bool(entry[2])


# Longest fixed text first, so "Đã lưu video {} giây: {}" is tried before "Đã lưu {}".
_PATTERNS = [
    (_compile(vi, tg), en, tg)
    for vi, en, tg in sorted(
        (_unpack_pattern(item) for item in EN_PATTERNS),
        key=lambda triple: -len(triple[0].replace("{}", "")),
    )
]
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=\S)")


def _slicer_settings():
    try:
        import slicer
        return slicer.app.userSettings()
    except Exception:
        return None


def language():
    """'vi' or 'en' (see the module docstring for the order)."""
    if _chosen in ("vi", "en"):
        return _chosen
    env = os.environ.get(ENV_KEY, "").strip().lower()
    if env in ("vi", "en"):
        return env
    settings = _slicer_settings()
    if settings is None:
        return "vi"
    stored = str(settings.value(SETTING_KEY, "") or "").strip().lower()
    if stored in ("vi", "en"):
        return stored
    interface = str(settings.value("language", "") or "").strip().lower()
    return "vi" if interface.startswith("vi") else "en"


def set_language(code, save=True):
    """Switch the language for this session (and later ones when save)."""
    global _chosen
    if code not in ("vi", "en"):
        raise ValueError(f"unknown language {code!r}")
    _chosen = code
    settings = _slicer_settings() if save else None
    if settings is not None:
        settings.setValue(SETTING_KEY, code)


def reset_language():
    """Forget the in-session choice (tests)."""
    global _chosen
    _chosen = None


def _is_known_term(part):
    stripped = part.strip()
    if not stripped:
        return False
    if stripped in EN:
        return True
    if stripped[:1].islower() and (stripped[:1].upper() + stripped[1:]) in EN:
        return True
    return False


def _english(text, context=None):
    """Exact entry, then a pattern, then the text split into lines, items and sentences."""
    if context is not None and (context, text) in EN_CONTEXT:
        return EN_CONTEXT[(context, text)]
    if text in EN:
        return EN[text]
    stripped = text.strip()
    if stripped != text:
        if not stripped:
            return text
        start = text.index(stripped)
        return text[:start] + _english(stripped, context=context) + text[start + len(stripped):]
    if text[:1].islower():
        upper = text[:1].upper() + text[1:]
        if context is not None and (context, upper) in EN_CONTEXT:
            english = EN_CONTEXT[(context, upper)]
            return english[:1].lower() + english[1:]
        if upper in EN:
            english = EN[upper]
            return english[:1].lower() + english[1:]
    if text[-1:] in ".:" and text[:-1] in EN:
        return EN[text[:-1]] + text[-1]
    for regex, template, translate_groups in _PATTERNS:
        match = regex.match(text)
        if match:
            if translate_groups:
                return template.format(*(_english(group) for group in match.groups()))
            return template.format(*match.groups())
    for sep in SEPARATORS[:4]:
        if sep in text:
            return sep.join(_english(part) for part in text.split(sep))
    sentences = _SENTENCE_END.split(text)
    if len(sentences) > 1:
        return " ".join(_english(s) for s in sentences)
    if "; " in text:
        return "; ".join(_english(part) for part in text.split("; "))
    if ", " in text:
        parts = text.split(", ")
        if all(_is_known_term(part) for part in parts):
            return ", ".join(_english(part) for part in parts)
    return text


def tr(text, lang=None, context=None):
    """The text in the panel language; unknown text comes back unchanged."""
    if not text or not isinstance(text, str):
        return text
    if (lang or language()) == "vi" or not translatable(text, context=context):
        return text
    return _english(text, context=context)


def tr_fmt(template, *args, context=None, lang=None, **kwargs):
    """Translate `template` first, then format with dynamic values.

    Raw strings/numbers stay verbatim so filenames, paths and DICOM series names are never
    mangled by translation. Wrap a value in T(...) when that argument should also be translated.
    """
    target_lang = lang or language()
    if target_lang == "vi":
        chosen = template
    else:
        if context is not None and (context, template) in EN_CONTEXT:
            chosen = EN_CONTEXT[(context, template)]
        elif template in EN:
            chosen = EN[template]
        else:
            chosen = tr(template, target_lang, context=context)
    resolved_args = [a.render(target_lang) if isinstance(a, Translatable) else a for a in args]
    resolved_kwargs = {k: (v.render(target_lang) if isinstance(v, Translatable) else v) for k, v in kwargs.items()}
    return chosen.format(*resolved_args, **resolved_kwargs)


def missing(texts):
    """The Vietnamese texts that still come out Vietnamese in English (for tests and audits)."""
    return sorted({t for t in texts if has_vietnamese(tr(t, "en"))})


# -- widgets -------------------------------------------------------------------------------

def set_context(widget, context):
    """Attach a translation context (e.g. 'play' for 'Chạy' -> 'Play') to a widget."""
    widget.setProperty(CONTEXT_PROPERTY, context)
    return widget


def _store_fmt_spec(widget, spec):
    global _fmt_seq
    old_token = widget.property(FMT_TOKEN_PROPERTY)
    if old_token in _fmt_specs:
        _fmt_specs.pop(old_token, None)
    _fmt_seq += 1
    token = f"fmt:{_fmt_seq}"
    _fmt_specs[token] = spec
    widget.setProperty(FMT_TOKEN_PROPERTY, token)


def _clear_fmt_spec(widget):
    old_token = widget.property(FMT_TOKEN_PROPERTY)
    if old_token is not None:
        _fmt_specs.pop(old_token, None)
        widget.setProperty(FMT_TOKEN_PROPERTY, None)


def _swap(widget, slot, current, setter, lang):
    """Translate one text slot, remembering its Vietnamese source in dynamic properties.

    If the code changed the text since the last pass, the new text is the source.
    """
    vi_key, shown_key = f"trVi_{slot}", f"trShown_{slot}"
    current = "" if current is None else str(current)
    if slot == "text":
        token = widget.property(FMT_TOKEN_PROPERTY)
        if token in _fmt_specs:
            if str(widget.property(shown_key)) == current:
                template, ctx, args, kwargs = _fmt_specs[token]
                text = tr_fmt(template, *args, context=ctx, lang=lang, **kwargs)
                widget.setProperty(shown_key, text)
                if text != current:
                    setter(text)
                return
            _clear_fmt_spec(widget)
    context = widget.property(CONTEXT_PROPERTY) if slot == "text" else None
    source = widget.property(vi_key)
    if source is None or str(widget.property(shown_key)) != current:
        source = current
    source = str(source)
    if not translatable(source, context=context):
        return
    text = tr(source, lang, context=context)
    widget.setProperty(vi_key, source)
    widget.setProperty(shown_key, text)
    if text != current:
        setter(text)


# Table cells are not QObjects: their Vietnamese source rides in two item data roles.
_ITEM_VI_ROLE, _ITEM_SHOWN_ROLE = 0x0100 + 701, 0x0100 + 702  # Qt.UserRole + n


def _swap_item(item, lang):
    current = item.text()
    source = item.data(_ITEM_VI_ROLE)
    if source is None or str(item.data(_ITEM_SHOWN_ROLE)) != current:
        source = current
    source = str(source)
    if not translatable(source):
        return
    text = tr(source, lang)
    item.setData(_ITEM_VI_ROLE, source)
    item.setData(_ITEM_SHOWN_ROLE, text)
    if text != current:
        item.setText(text)


def _is_skipped(widget):
    """Skip explicitly marked widgets and anything nested inside a qMRMLNodeComboBox.

    In Slicer, qMRMLNodeComboBox wraps an inner ctkComboBox whose items are MRML node names
    (DICOM series descriptions, segmentation names) rather than translatable UI labels.
    """
    cur = widget
    while cur is not None:
        if cur.property(SKIP_PROPERTY) or cur.inherits("qMRMLNodeComboBox"):
            return True
        parent = getattr(cur, "parent", None)
        cur = parent() if callable(parent) else None
    return False


def _translate_widget(widget, lang):
    if _is_skipped(widget):
        return
    if widget.inherits("QLabel") or widget.inherits("QAbstractButton"):
        _swap(widget, "text", widget.text, lambda t: widget.setText(t), lang)
    if widget.inherits("QGroupBox"):
        _swap(widget, "title", widget.title, lambda t: widget.setTitle(t), lang)
    if widget.inherits("QLineEdit"):
        _swap(widget, "placeholder", widget.placeholderText, lambda t: widget.setPlaceholderText(t), lang)
    if widget.isWindow() or widget.inherits("QDockWidget") or widget.inherits("QToolBar"):
        _swap(widget, "window", widget.windowTitle, lambda t: widget.setWindowTitle(t), lang)
    _swap(widget, "tip", widget.toolTip, lambda t: widget.setToolTip(t), lang)
    if widget.inherits("QComboBox") and not widget.inherits("qMRMLNodeComboBox"):
        for i in range(widget.count):
            _swap(widget, f"item{i}", widget.itemText(i), lambda t, i=i: widget.setItemText(i, t), lang)
    if widget.inherits("QTabWidget"):
        for i in range(widget.count):
            _swap(widget, f"tab{i}", widget.tabText(i), lambda t, i=i: widget.setTabText(i, t), lang)
    if widget.inherits("QTableWidget"):
        skip_cells = bool(widget.property(SKIP_CELLS_PROPERTY))
        for i in range(widget.columnCount):
            item = widget.horizontalHeaderItem(i)
            if item is not None:
                _swap_item(item, lang)
            if not skip_cells:
                for row in range(widget.rowCount):
                    cell = widget.item(row, i)
                    if cell is not None:
                        _swap_item(cell, lang)


def set_text(widget, text, *args, context=None, **kwargs):
    """widget.setText(tr(text)), keeping the Vietnamese so a later switch can redo it.

    When format arguments are given, uses tr_fmt() and stores the template + arguments so a
    later EN <-> VI switch re-renders without mangling filenames or series names.
    """
    text = "" if text is None else str(text)
    ctx = context if context is not None else widget.property(CONTEXT_PROPERTY)
    if args or kwargs:
        shown = tr_fmt(text, *args, context=ctx, **kwargs)
        _store_fmt_spec(widget, (text, ctx, args, kwargs))
        widget.setProperty("trVi_text", None)
        widget.setProperty("trShown_text", shown)
        widget.setText(shown)
        return shown
    _clear_fmt_spec(widget)
    shown = tr(text, context=ctx)
    widget.setProperty("trVi_text", text)
    widget.setProperty("trShown_text", shown)
    widget.setText(shown)
    return shown


def translate_tree(root, lang=None):
    """Translate every widget under root (root included); returns how many were looked at."""
    if root is None:
        return 0
    lang = lang or language()
    widgets = [root] + list(root.findChildren("QWidget"))
    for widget in widgets:
        _translate_widget(widget, lang)
    return len(widgets)


def visible_texts(root):
    """Every text a person can read under root: (object name or class, text)."""
    found = []
    for widget in [root] + list(root.findChildren("QWidget")):
        if _is_skipped(widget):
            continue
        name = widget.objectName or widget.className()
        if widget.inherits("QLabel") or widget.inherits("QAbstractButton"):
            found.append((name, widget.text))
        if widget.inherits("QGroupBox"):
            found.append((name, widget.title))
        if widget.toolTip:
            found.append((name, widget.toolTip))
        if widget.inherits("QComboBox") and not widget.inherits("qMRMLNodeComboBox"):
            found.extend((name, widget.itemText(i)) for i in range(widget.count))
        if widget.inherits("QTableWidget"):
            skip_cells = bool(widget.property(SKIP_CELLS_PROPERTY))
            for i in range(widget.columnCount):
                cells = [widget.horizontalHeaderItem(i)]
                if not skip_cells:
                    cells += [widget.item(r, i) for r in range(widget.rowCount)]
                found.extend((name, cell.text()) for cell in cells if cell is not None)
    return [(n, t) for n, t in found if t]


_buttons = []
_listeners = []


def register_root(widget):
    """Remember a panel so a language switch reaches it; translates it now."""
    if widget is not None and widget not in _roots:
        _roots.append(widget)
    translate_tree(widget)


def on_language_changed(callback):
    """Call callback() after every switch (to rewrite texts that are composed, not stored)."""
    if callback not in _listeners:
        _listeners.append(callback)


def _alive(items, use):
    kept = []
    for item in items:
        try:
            use(item)
            kept.append(item)
        except Exception:  # a deleted widget or a closed panel's method
            continue
    items[:] = kept


def retranslate_all(lang=None):
    """Translate every registered panel that still exists, then tell the listeners."""
    _alive(_roots, lambda w: translate_tree(w, lang))
    _alive(_buttons, lambda b: b.setText(_other_code()))
    _alive(_listeners, lambda callback: callback())


def _other_code():
    return "EN" if language() == "vi" else "VI"


def switch_language():
    """Vietnamese <-> English for every registered panel; saved for the next start."""
    set_language("en" if language() == "vi" else "vi")
    retranslate_all()


def language_button():
    """A text button naming the other language ("EN" on a Vietnamese panel)."""
    import qt
    button = qt.QPushButton(_other_code())
    button.setProperty(SKIP_PROPERTY, True)
    button.setObjectName("LanguageButton")
    button.clicked.connect(lambda *_args: switch_language())
    _buttons.append(button)
    return button
