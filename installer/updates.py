"""One release check or a player-requested Setup download, run by the game's menu."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

from .channels import CHANNELS, PRERELEASE_CHANNELS, STABLE, parse_tag

# Fork: the in-game checker must only ever offer this fork's own releases, never upstream's,
# which would install the official build over the fork. Fork releases are dated branch tags
# (<channel>-YYYY-MM-DD-HHMM, installer/channels.py) carrying TotK-Setup-main-windows.zip.
# Every channel but main publishes as a GitHub prerelease and main as the stable Latest;
# the tag prefix is the channel,
# and a build only ever sees newer releases of its own branch (identified by the commit
# suffix of its version matching a release's target_commitish, or by the canal stamped in the
# build kit's manifiesto.json), so channels never cross. Every check leaves one line in
# build-cache/update-check.log saying what it decided and why.
REPO = 'Gothan15/totk-pc-recomp'
BRANCHES = CHANNELS   # installer/channels.py: every release branch, rerun2 included
WIN = os.name == 'nt'


def parse(tag):
    """A fork release tag as (branch, comparable date tuple), else None (installer/channels.py)."""
    return parse_tag(tag)


def version(text):
    """A fork release tag (dev-2026-12-12-1618) as a comparable tuple, else None."""
    parsed = parse(text)
    return parsed[1] if parsed else None


def canal_kit():
    """The branch stamped in the manifiesto.json beside this package (the build kit carries it,
    installer/layout.py KIT_ITEMS), or None. It names the branch even when this build's own
    release is no longer in the list, where the menu's saved channel alone would offer main
    over a rerun/dev build."""
    try:
        texto = (Path(__file__).resolve().parent.parent / 'manifiesto.json').read_text(
            encoding='utf-8')
        canal = json.loads(texto).get('canal')
    except (OSError, ValueError, AttributeError):
        return None
    return canal if canal in BRANCHES else None


def select(releases, current, channel, canal=None):
    if channel not in ('stable', 'preview'):
        raise ValueError('unknown channel')
    commit = current.partition('+')[2]
    own = None          # (branch, date) of the release this build came from, when listed
    candidates = []
    for release in releases:
        parsed = parse(release['tag_name'])
        if release['draft'] or not parsed:
            continue
        branch, number = parsed
        # main is the stable channel: a main tag marked prerelease is not a stable release.
        # rerun/dev tags are prereleases by policy; ones published before that policy carry
        # the full-release flag, and the tag prefix still proves their branch, so they count.
        if branch == STABLE and release.get('prerelease'):
            continue
        target = release.get('target_commitish') or ''
        if commit and target.startswith(commit) and (own is None or number > own[1]):
            own = branch, number
        candidates.append((branch, number, release))
    if own:
        # Never cross branches: a rerun/dev build sees only its own branch's newer
        # prereleases and a main build only newer stable main, whatever channel the menu
        # saved (its default is stable, which must not offer main over a rerun build).
        wanted, floor = {own[0]}, own[1]
    elif canal in BRANCHES:
        # Own release not listed, but the kit's manifiesto names the branch: that branch only,
        # whatever channel the menu saved. No date floor is known, so the newest of the branch
        # is the offer (an unlisted own release is an old one, outside the newest 100).
        wanted, floor = {canal}, None
    elif channel == 'stable':
        # Own release not listed (local or very old build): stable means main only.
        wanted, floor = {STABLE}, None
    else:
        # Preview with no own release listed: the prerelease branches, never main.
        wanted, floor = set(PRERELEASE_CHANNELS), None
    found = None
    best = floor
    for branch, number, release in candidates:
        if branch not in wanted or (best and number <= best):
            continue
        names = ['TotK-Setup-main-windows.zip'] if WIN else []
        assets = {asset['name']: asset for asset in release['assets']}
        for name in names:
            asset = assets.get(name)
            if asset and asset['size'] > 0 and re.fullmatch('sha256:[0-9a-f]{64}', asset.get('digest') or ''):
                found = release['tag_name'], asset, release.get('body') or ''
                best = number
                break
    return found


def notes(body):
    body = re.sub(r'(?m)^> ?', '', body.replace('\r', ''))
    body = re.sub(r'(?m)^#+ |\*\*|`|\x00', '', body)
    data = body.strip().encode('utf-8')
    return data.decode() if len(data) < 4096 else data[:4092].decode('utf-8', 'ignore') + '...'


def report(path, phase, tag='', percent=0, body=''):
    # A menu poll must see a complete message, even while the next percentage is being written.
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(f'{phase}\n{tag}\n{percent}\n{body}', encoding='utf-8', newline='\n')
    for attempt in range(5):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.02)  # Windows cannot replace a file while a menu poll has it open.


def download(path, tag, asset, result):
    url = f'https://github.com/{REPO}/releases/download/{tag}/{asset["name"]}'
    size, written, percent = asset['size'], 0, 0
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=30) as response, path.open('xb') as f:
        while chunk := response.read(1024 * 1024):
            written += len(chunk)
            if written > size:
                raise ValueError('oversized download')
            digest.update(chunk)
            f.write(chunk)
            if written * 100 // size != percent:
                percent = written * 100 // size
                report(result, 'downloading', tag, percent)
    if written != size or 'sha256:' + digest.hexdigest() != asset['digest']:
        raise ValueError('incomplete or corrupt download')


def unpack(archive, dest):
    # tools/make_release.py writes one directory containing Setup and all its dependencies.
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if '\\' in name or ':' in name or name.startswith('/') or '..' in name.split('/'):
                raise ValueError('invalid release path')
        z.extractall(dest)
    setup, = dest.glob('*/TotK-Setup.exe')
    return setup


def install(folder, tag, asset, pid, result):
    cache = folder / 'build-cache'
    env = os.environ.copy()
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        package = Path(tmp) / 'download'
        download(package, tag, asset, result)
        if WIN:
            stage = Path(tmp) / 'setup'
            exe = unpack(package, stage).relative_to(stage)
            target = cache / 'update-setup'
            (stage / '.totk-download').touch()
            if (target / '.totk-download').is_file():
                shutil.rmtree(target)
            stage.rename(target)
            setup = target / exe
        else:
            # The installed game's rebuild command keeps using its AppImage. Preserve that file
            # until the new setup has written its own rebuild command, even if setup is cancelled.
            setup = cache / 'update-1.AppImage'
            if os.environ.get('APPIMAGE') == str(setup):
                setup = cache / 'update-2.AppImage'
            package.chmod(0o755)
            package.replace(setup)
            for name in ('APPIMAGE', 'APPDIR', 'ARGV0', 'PYTHONPATH', 'TCL_LIBRARY', 'TK_LIBRARY'):
                env.pop(name, None)
    subprocess.Popen([setup, '--self-update', folder, '--wait-pid', pid], cwd=setup.parent, env=env,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _log(folder, mensaje):
    """One diagnostic line per check in build-cache/update-check.log. Best effort only."""
    try:
        with open(folder / 'build-cache' / 'update-check.log', 'a', encoding='utf-8') as f:
            f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + mensaje + '\n')
    except OSError:
        pass


def run(folder, current, channel, pid, action, result):
    canal = canal_kit()
    try:
        # 100, not 20: the build's own release has to be in the list for its branch to be
        # known, and feature-branch releases share the list with the channels.
        url = f'https://api.github.com/repos/{REPO}/releases?per_page=100'
        peticion = urllib.request.Request(
            url, headers={'User-Agent': 'TotK-Setup',
                          'Accept': 'application/vnd.github+json'})
        with urllib.request.urlopen(peticion, timeout=10) as response:
            found = select(json.load(response), current, channel, canal)
        if action == 'check':
            if found:
                report(result, 'available', found[0], body=notes(found[2]))
            else:
                report(result, 'current')
            _log(folder, f'version {current}, canal del menu {channel}, canal del kit '
                         f'{canal}: {"disponible " + found[0] if found else "al dia"}')
        elif found and found[0] == action:
            report(result, 'downloading', action)
            install(folder, action, found[1], pid, result)
            report(result, 'ready', action, 100)
            _log(folder, f'version {current}: descargado el Setup {action}')
        else:
            report(result, 'failed')
            _log(folder, f'version {current}, canal del menu {channel}, canal del kit '
                         f'{canal}: se pidio {action} y la candidata es '
                         f'{found[0] if found else "ninguna"}')
    except Exception as e:
        # An HTTP 403 here is usually GitHub's unauthenticated rate limit (60/hour per IP).
        report(result, 'failed')
        _log(folder, f'version {current}, canal del menu {channel}, canal del kit {canal}: '
                     f'fallo {type(e).__name__} {e}')


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve(), *sys.argv[2:6], Path(sys.argv[6]))
