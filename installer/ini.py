"""totk.ini: the one parser for it, and setting the game language without touching anything else.

ini_value and ini_values read a totk.ini text the way runtime/cfg.c cfg_load and add do: sections only
group, '#' or ';' at the start of a line is a comment, a key is case-insensitive with an optional totk_
prefix, a value is the rest of the line trimmed and optionally double-quoted (a trailing comment is part
of the value), an empty value counts as unset and the last nonempty line of a key wins. Every Python
reader of totk.ini goes through these two, so the installer, the prompts generator and the shader-cache
packer cannot drift from the game or from each other.

A new file starts from totk.ini.example, whose lines are all commented defaults. The language goes into `lang`
(a Switch language code, runtime/ov_system.c): the last active `lang = ...` line is rewritten in place, else the commented
`# lang = ...` line of the example is activated, else the line is added to [language] (created at the end if
missing). Choosing auto removes every active language override and keeps the locale setting.
Other lines, comments and line order stay as they are.
"""
import os
import re
from pathlib import Path

# runtime/ov_system.c: the codes TOTK_LANG offers. Each language appears once, under the code the game accepts.
LANGUAGES = ('ja', 'en-US', 'en-GB', 'fr', 'fr-CA', 'de', 'it', 'es', 'es-419', 'nl', 'pt', 'pt-BR', 'ru', 'ko',
             'zh-Hans', 'zh-Hant')
LANGUAGE_CHOICES = LANGUAGES + ('auto',)   # installer-only; omit LANG in the runtime INI
# Older installer builds wrote these two codes; they are read as the canonical ones and rewritten on the next install.
ALIASES = {'zh-CN': 'zh-Hans', 'zh-TW': 'zh-Hant'}
# Their text falls back to the Switch shared fonts (runtime/ov_system.c), which the fonts step extracts from the
# firmware folder when the player gives one.
NEED_SHARED_FONTS = ('ko', 'zh-Hans', 'zh-Hant')

ACTIVE = re.compile(r'^(\s*)(?:totk_)?lang(\s*=\s*)(.*?)(\s*)$', re.IGNORECASE)
COMMENTED = re.compile(r'^\s*[#;]\s*(?:totk_)?lang\s*=.*$', re.IGNORECASE)
SECTION = re.compile(r'^\s*\[(.*)\]\s*$')
LINE = re.compile(r'^\s*(?:totk_)?(\w+)\s*=(.*)$', re.IGNORECASE)


def ini_values(text):
    """Every key a totk.ini text sets, as {KEY: value}: upper-case, without the totk_ prefix,
    the last nonempty line winning (the module docstring)."""
    values = {}
    for line in (text or '').lstrip('\ufeff').splitlines():
        m = LINE.match(line)
        if not m:
            continue
        value = m.group(2).strip()
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        if value:   # cfg.c add ignores empty values, including an empty quoted string
            values[m.group(1).upper()] = value
    return values


def ini_value(text, name):
    """The value totk.ini text sets for name (prefix and case ignored), or None when it sets none."""
    return ini_values(text).get(name.upper().removeprefix('TOTK_'))


def canonical_language(lang):
    """The code LANGUAGES lists for lang: an alias of an older installer build is mapped, anything else is kept."""
    return ALIASES.get(lang, lang)


def set_language(text, lang):
    """text with `lang = <lang>` (an alias written as its canonical code); see the module docstring."""
    lang = canonical_language(lang)
    lines = text.splitlines()
    if lang == 'auto':
        # Remove every active override so an older duplicate cannot become effective again.
        return '\n'.join(line for line in lines if not ACTIVE.match(line)) + '\n'
    # runtime/cfg.c add gives the last non-empty value priority, regardless of section or the totk_ prefix.
    for i in range(len(lines) - 1, -1, -1):
        m = ACTIVE.match(lines[i])
        if m:
            lines[i] = f'{m.group(1)}lang{m.group(2)}{lang}'
            return '\n'.join(lines) + '\n'
    for i, line in enumerate(lines):
        if COMMENTED.match(line):
            lines[i] = f'lang = {lang}'
            return '\n'.join(lines) + '\n'
    for i, line in enumerate(lines):
        m = SECTION.match(line)
        if m and m.group(1).strip().lower() == 'language':
            lines.insert(i + 1, f'lang = {lang}')
            return '\n'.join(lines) + '\n'
    if lines and lines[-1].strip():
        lines.append('')
    lines += ['[language]', f'lang = {lang}']
    return '\n'.join(lines) + '\n'


def get_language(text):
    return ini_value(text, 'lang')


def read_language(dest, *, automatic=False):
    """Read an override, or auto when requested and a readable INI has no active override."""
    try:
        text = (Path(dest) / 'totk.ini').read_text(encoding='utf-8-sig')
    except (OSError, UnicodeDecodeError):
        return None
    value = get_language(text)
    return "auto" if automatic and value is None else canonical_language(value)


def installed_language(dest, state):
    """For updates, prefer the player's current supported language to the install record."""
    current = read_language(dest, automatic=True)
    return current if current in LANGUAGE_CHOICES else canonical_language(state.get('lang'))


def write(dest, lang, example=None):
    """Write dest/totk.ini with lang; an existing file keeps its other lines. Returns the path."""
    path = Path(dest) / 'totk.ini'
    if path.is_file():
        text = path.read_text(encoding='utf-8-sig')
    elif example and Path(example).is_file():
        text = Path(example).read_text(encoding='utf-8')
    else:
        text = ''
    new = set_language(text, lang)
    if path.is_file() and new == text:
        return path
    tmp = path.with_name('totk.ini.tmp')
    tmp.write_text(new, encoding='utf-8', newline='\n')
    os.replace(tmp, path)
    return path
