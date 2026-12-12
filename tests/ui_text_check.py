"""Every catalog id a menu row can show has English and Spanish text: no blank row, no NULL label.

    python tests/ui_text_check.py

runtime/ui_text.c holds one array per language, indexed by the UiTextId enum of runtime/ui_text.h, and a
missing entry falls back to English (ui_text_in). That fallback is only safe while the English entry exists:
TOTK_GRASS_FAR shipped its ids with neither English nor Spanish text, so its row drew blank and stepping it
to a value whose name was also missing dereferenced NULL and crashed the game. The probe in
runtime/ov_probe.c checks the same catalog, but it needs a build; this reads the sources, so it runs anywhere.

Fails when an id has no English entry (the fallback every other language lands on), when an id has no Spanish
entry (the menu's second language; rows after UI_MENU_LAST_ID carry English and Spanish by design, and the
older rows are translated), when an entry is an empty string, or when an English or Spanish text leaves no
room for the note the description pane appends (UI_DESC_BYTES, option_rows.cpp desc_set). The three SDL
software-keyboard hints are English only by design (ui_text.h: its debug font draws ASCII) and are exempt
from the Spanish rule. No game files, no build.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALIASES = {'UI_MENU_FIRST', 'UI_MENU_LAST_ID', 'UI_TEXT_COUNT'}   # enum markers, not text
SPANISH_EXEMPT = {'UI_SWKBD_SDL_KEYS_HINT', 'UI_SWKBD_SDL_PAD_HINT1', 'UI_SWKBD_SDL_PAD_HINT2'}
# What the SWKBD(...) and LANG_NAMES macros expand to inside each language array (ui_text.c).
MACRO_IDS = ({'UI_SWKBD_TITLE', 'UI_SWKBD_PROMPT', 'UI_SWKBD_DEFAULT_NAME', 'UI_SWKBD_OK', 'UI_SWKBD_CANCEL',
              'UI_SWKBD_PAD_HINT'})


def enum_ids(header):
    """The UiTextId names in source order, aliases and the count marker aside."""
    body = header[header.index('typedef enum'):header.index('} UiTextId')]
    body = re.sub(r'//.*', '', body)
    body = re.sub(r'/\*.*?\*/', '', body, flags=re.S)
    ids = []
    for part in body.split(','):
        match = re.search(r'\b(UI_[A-Z0-9_]+)\b', part)
        if match and match.group(1) not in ALIASES:
            ids.append(match.group(1))
    return ids


def language_entries(catalog, array, ids):
    """{id: text} of one language array: its designated initializers, plus the macro rows when it uses them.

    A text may be several string literals in a row; only the first is captured, which is enough to tell an
    empty entry from a real one and to bound its length from below.
    """
    start = catalog.index(f'static const char *const {array}[UI_TEXT_COUNT]')
    end = catalog.index('\n};', start)
    block = catalog[start:end]
    entries = dict(re.findall(r'\[(UI_[A-Z0-9_]+)\]\s*=\s*"((?:[^"\\]|\\.)*)"', block))
    if 'SWKBD(' in block:
        entries.update({name: 'x' for name in MACRO_IDS})
    if 'SWKBD(' in block or 'LANG_NAMES' in block:
        entries.update({name: 'x' for name in ids if name.startswith('UI_MENU_LANGNAME_')})
    return entries


def main():
    header = (ROOT / 'runtime' / 'ui_text.h').read_text(encoding='utf-8')
    catalog = (ROOT / 'runtime' / 'ui_text.c').read_text(encoding='utf-8')
    ids = enum_ids(header)
    desc_bytes = int(re.search(r'UI_DESC_BYTES = (\d+)', header).group(1))
    problems = []
    for array, language, exempt in (('text_en', 'English', set()), ('text_es', 'Spanish', SPANISH_EXEMPT)):
        entries = language_entries(catalog, array, ids)
        for name in ids:
            if name in exempt:
                continue
            if name not in entries:
                problems.append(f'{name}: no {language} text in runtime/ui_text.c ({array}); its menu row '
                                f'would show blank' + (', and every other language falls back to it'
                                                       if array == 'text_en' else ''))
            elif not entries[name]:
                problems.append(f'{name}: empty {language} text in runtime/ui_text.c ({array})')
            elif len(entries[name].encode('utf-8')) + 256 >= desc_bytes:
                problems.append(f'{name}: {language} text leaves no room for a note in the description pane '
                                f'({desc_bytes} bytes)')
        problems += [f'{name}: {language} text in runtime/ui_text.c ({array}) for an id the enum does not have'
                     for name in sorted(set(entries) - set(ids))]
    for problem in problems:
        print(problem)
    print(f'ui_text_check: {len(ids)} ids, English and Spanish checked, {len(problems)} problems')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
