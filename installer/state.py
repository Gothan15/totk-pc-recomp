"""totk-install.json in the install folder: what built it and which steps finished.

    {"format": 1, "release": "...", "lang": "en-US",
     "inputs": {"base": {"name", "size", "sha256"}, "update": {...}},
     "steps": {"<step>": {"key": "<input fingerprint>", "release": "...", "finished": "<UTC time>", "seconds": 12.3,
                          ...the step's own fields}},
     "run": {"release": "...", "mode": "update", "started": "<UTC time>", "step": "<step running or null>",
             "finished_steps": [...], "result": "cancelled" (only when the run got to write it)}}

A step's key fingerprints everything its output depends on (runner.py), so a step whose recorded key equals the
current one and whose output still checks out is not run again. The file is replaced atomically after each step.

"release" names the last setup run that finished whole: it moves only at the end of a successful run. While a run
is going -- and after one that was cancelled, failed or killed -- "run" journals it, so the next setup on this
folder knows the installation was left half updated instead of counting it as installed: it verifies every kept
step's output in full and redoes the ones that do not check out (runner.py). A successful run removes "run".

No key value or keys file content is ever stored.
"""
import datetime
import json
import os
from pathlib import Path

NAME = 'totk-install.json'
FORMAT = 1


class StateError(Exception):
    def __init__(self, id, path):
        super().__init__(id)
        self.id, self.path = id, path


def empty(release):
    return {'format': FORMAT, 'release': release, 'inputs': {}, 'steps': {}}


def load(dest):
    """The state of dest, or None when the folder has none. StateError for an unreadable or newer file."""
    path = Path(dest) / NAME
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        raise StateError('state.unreadable', path) from None
    if not isinstance(data, dict):
        raise StateError('state.unreadable', path)
    version = data.get('format', 0)
    if type(version) is not int or version < 0:
        raise StateError('state.unreadable', path)
    if version > FORMAT:
        raise StateError('state.newer_format', path)
    # The GUI and resume planner read these fields before running a step. A JSON value of the wrong type must take
    # the same error path as unreadable JSON, rather than raising from their comparisons or dict lookups.
    for name in ('release', 'lang', 'version'):
        if name in data and not isinstance(data[name], str):
            raise StateError('state.unreadable', path)
    for name in ('steps', 'inputs'):
        records = data.get(name, {} if name == 'inputs' else None)
        if not isinstance(records, dict) or any(not isinstance(record, dict) for record in records.values()):
            raise StateError('state.unreadable', path)
    data.setdefault('inputs', {})   # older records may omit it; the extraction step expects a dictionary
    # A record whose fields have the wrong types is corruption in one step, not in the whole installation:
    # drop it, so that step runs again from zero and the rest of the progress is kept. The same for an input
    # record the extraction compares against, and for the run journal: a journal that cannot be read still
    # proves a run was interrupted, so it stays as a bare marker and the next run verifies everything kept.
    data['steps'] = {name: record for name, record in data['steps'].items() if _step_record_ok(record)}
    data['inputs'] = {name: record for name, record in data['inputs'].items() if _input_record_ok(record)}
    if 'run' in data and not _run_ok(data['run']):
        data['run'] = {'corrupt': True}
    return data


def _step_record_ok(record):
    if not isinstance(record.get('key'), str):
        return False
    for name in ('release', 'finished', 'exe_sha256', 'xlate_sha256', 'patches_key', 'shader_key', 'style',
                 'romfs_index_sha256'):
        if name in record and not isinstance(record[name], str):
            return False
    for name in ('seconds', 'romfs_size', 'romfs_mtime_ns', 'bytes'):
        if name in record and type(record[name]) not in (int, float):
            return False
    for name in ('folders', 'sizes'):
        if name in record and not (isinstance(record[name], list)
                                   and all(isinstance(v, str) for v in record[name])):
            return False
    if 'dll_sha256' in record and not (isinstance(record['dll_sha256'], dict) and all(
            isinstance(k, str) and isinstance(v, str) for k, v in record['dll_sha256'].items())):
        return False
    return True


def _input_record_ok(record):
    return (isinstance(record.get('name'), str) and type(record.get('size')) is int
            and isinstance(record.get('sha256'), str)
            and ('mtime_ns' not in record or type(record['mtime_ns']) is int))


def _run_ok(run):
    if not isinstance(run, dict):
        return False
    for name in ('release', 'mode', 'started', 'ended', 'result'):
        if name in run and not isinstance(run[name], str):
            return False
    if 'step' in run and run['step'] is not None and not isinstance(run['step'], str):
        return False
    finished = run.get('finished_steps', [])
    return isinstance(finished, list) and all(isinstance(v, str) for v in finished)


def quarantine(dest):
    """Move an unreadable totk-install.json aside (never delete it) and return where it went, or None when
    there is none or it cannot be moved. The caller rebuilds the state from zero over an install folder it
    recognised by its files (installer/steps.py looks_like_install)."""
    path = Path(dest) / NAME
    if not path.is_file():
        return None
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')
    aside = path.with_name(f'{NAME}.corrupt-{stamp}')
    n = 1
    while aside.exists():
        n += 1
        aside = path.with_name(f'{NAME}.corrupt-{stamp}-{n}')
    try:
        os.replace(path, aside)
    except OSError:
        return None
    return aside


def save(dest, data):
    path = Path(dest) / NAME
    tmp = path.with_name(NAME + '.tmp')
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def looks_like_install(dest):
    """Whether dest holds an installed recomp, by its files: the extracted game (romfs/ and exefs/) and the
    game or its build kit beside them. This recognises an installation whose totk-install.json was lost or
    corrupted, so the setup recovers it (verifying the extraction, rebuilding the rest) instead of refusing
    the folder as not empty or demanding the game files again."""
    dest = Path(dest)
    exe = 'totk.exe' if os.name == 'nt' else 'totk'
    return ((dest / 'romfs' / 'romfs.bin').is_file() and (dest / 'romfs' / 'index.json').is_file()
            and (dest / 'exefs' / 'main').is_file()
            and ((dest / exe).is_file() or (dest / 'build-kit').is_dir() or (dest / 'totk.ini').is_file()))
