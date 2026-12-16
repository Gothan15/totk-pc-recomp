"""The setup updating itself from the project's GitHub releases (tools/make_partes.py).

A release publishes, beside the full zip as always, one zip per component — 'python' (python/), the
'compilador' (llvm/) and 'codigo' (everything else) — and manifiesto.json with each zip's hash and
size and each component's content hash. The window shows itself first and runs this module while it says it is
checking (installer/gui.py), so a slow network never leaves the player looking at nothing; it compares the folder's own manifiesto.json with the newest release of its own branch and downloads,
verifies and unpacks only the components whose content hash changed. Nothing is applied until every
download has verified, so a cancelled or failed update leaves the folder exactly as it was, and the
next start tries again.

Channels: rerun and dev publish as GitHub prereleases and main as the stable Latest, so
/releases/latest is main alone and must never update a rerun/dev setup across branches. The
manifiesto carries the branch it was built from ('canal', stamped by tools/make_partes.py from
GITHUB_REF_NAME); only the newest release tagged for that same branch is a candidate. A manifiesto
without a known canal (built before the stamp) still updates when its VERSION commit belongs to
exactly one branch's release (that release's target_commitish carries the commit): the branch is
proved, not guessed. With no such proof it does not self-update at all: failing closed beats
crossing branches, and the in-game checker still offers the full Setup zip. Every check leaves one
line in actualizacion.log saying what it decided and why, so a setup that stays old can be read.

The python component is the exception: the running pythonw cannot replace its own folder, so its
verified zip waits in actualizacion/ with an aplicar.json marker and this module asks for a restart;
the launcher (installer/launcher/launcher.c), which exits before python starts, unpacks it with
tar.exe and puts the staged manifiesto-nuevo.json in manifiesto.json's place.

Any failure — no network, no answer, an old folder with no manifiesto.json — returns OK and the
window opens with what there is. TOTK_NO_AUTOUPDATE=1 in the environment skips the check entirely.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from . import recent
from .guilogic import Catalog, amount

API = 'https://api.github.com/repos/Gothan15/totk-pc-recomp/releases?per_page=100'
CANALES = ('rerun2', 'rerun', 'dev', 'main')   # the release branches; main is stable, the rest prerelease
COMPONENTES = ('python', 'compilador', 'codigo')
STAGING = 'actualizacion'      # the staging folder inside the setup folder
OK, RESTART = 'ok', 'restart'   # check_and_update's answers: open the window, or relaunch the setup
TIMEOUT = 30                    # seconds without an answer before a read gives up


def _peticion(url):
    return urllib.request.Request(url, headers={'User-Agent': 'TotK-Setup',
                                                'Accept': 'application/vnd.github+json'})


def _leer_json(url):
    with urllib.request.urlopen(_peticion(url), timeout=TIMEOUT) as r:
        return json.loads(r.read().decode('utf-8'))


def _canal(texto):
    """The branch a manifiesto was built from ('canal'), or None when it carries no known one:
    a manifiesto from before the stamp, or a local build, must not self-update across branches."""
    try:
        canal = json.loads(texto).get('canal')
    except (ValueError, AttributeError):
        return None
    return canal if canal in CANALES else None


def pre_release_default(canal):
    """The switch's default by channel: rerun/dev publish as prereleases, so on; main is the
    stable Latest, so off."""
    return canal in ('rerun2', 'rerun', 'dev')


def _log(root, mensaje):
    """One diagnostic line per check in actualizacion.log, beside the setup. Best effort only:
    a folder that cannot be written must not stop the window opening."""
    try:
        with open(Path(root) / 'actualizacion.log', 'a', encoding='utf-8') as f:
            f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + mensaje + '\n')
    except OSError:
        pass


def _canal_inferido(releases, root):
    """The branch proved by this folder's VERSION commit, or None. A manifiesto from before the
    canal stamp carries no branch, but VERSION is 'semver+commit' (tools/make_release.py) and the
    release this folder came from carries that commit as its target_commitish. Exactly one
    branch may claim it: the same commit released on two branches proves nothing."""
    try:
        commit = (Path(root) / 'VERSION').read_text(encoding='utf-8').strip().partition('+')[2]
    except OSError:
        return None
    if not commit:
        return None
    ramas = set()
    for release in releases:
        m = re.fullmatch(r'(rerun2|rerun|dev|main)-\d{4}-\d{2}-\d{2}-\d{4}',
                         release.get('tag_name') or '')
        if m and not release.get('draft') \
                and (release.get('target_commitish') or '').startswith(commit):
            ramas.add(m.group(1))
    return ramas.pop() if len(ramas) == 1 else None


def canal_actual(layout):
    """The branch this setup was built from, from its manifiesto, or None."""
    try:
        return _canal((Path(layout.root) / 'manifiesto.json').read_text(encoding='utf-8'))
    except OSError:
        return None


def _elegir_release(releases, canal, pre_release=None):
    """The newest candidate release, or None. The tag prefix is the channel
    (rerun-/dev-/main-YYYY-MM-DD-HHMM). With the pre-release switch off only full releases of
    this setup's own branch count (main stable; rerun/dev legacy full-flagged ones). With it on
    (the rerun/dev default) the own branch's prereleases count too, and a main setup that opts
    in also sees the rerun/dev prereleases, newest by date. Drafts and upstream-style tags
    never count."""
    if canal not in CANALES:
        return None
    if pre_release is None:
        pre_release = pre_release_default(canal)
    mejor = None
    for release in releases:
        m = re.fullmatch(r'(rerun2|rerun|dev|main)-(\d{4})-(\d{2})-(\d{2})-(\d{4})',
                         release.get('tag_name') or '')
        if not m or release.get('draft'):
            continue
        rama = m.group(1)
        if rama != canal and not (pre_release and canal == 'main' and rama in ('rerun2', 'rerun', 'dev')):
            continue
        if release.get('prerelease') and not pre_release:
            continue
        if rama == 'main' and release.get('prerelease'):
            continue
        if not any(a.get('name') == 'manifiesto.json' for a in release.get('assets', [])):
            continue
        fecha = tuple(int(g) for g in m.groups()[1:])
        if mejor is None or fecha > mejor[0]:
            mejor = fecha, release
    return mejor[1] if mejor else None


def _manifiesto(texto):
    """A parsed manifiesto.json as {nombre: componente}, or None when it is not one of ours: every
    component the updater may touch must be named, with its zip's name, hash and size and its content
    hash — an unknown or malformed manifest stops the update before anything is downloaded."""
    try:
        datos = json.loads(texto)
        if datos.get('formato') != 1:
            return None
        out = {}
        for c in datos['componentes']:
            if c['nombre'] not in COMPONENTES or Path(c['archivo']).name != c['archivo']:
                return None
            out[c['nombre']] = {'nombre': c['nombre'], 'archivo': c['archivo'],
                                'sha256': str(c['sha256']), 'bytes': int(c['bytes']),
                                'contenido': str(c['contenido'])}
        return out if set(out) == set(COMPONENTES) else None
    except (ValueError, KeyError, TypeError):
        return None


def _descargar(url, destino, progreso, hechos, total):
    """Stream url into destino, counting its bytes into the window's progress (hechos of total so
    far, across every component). False when the window's Cancel was pressed."""
    with urllib.request.urlopen(_peticion(url), timeout=TIMEOUT) as r, open(destino, 'wb') as f:
        while True:
            bloque = r.read(1 << 18)
            if not bloque:
                return True
            f.write(bloque)
            hechos[0] += len(bloque)
            if not progreso.avance(hechos[0], total):
                return False


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for bloque in iter(lambda: f.read(1 << 20), b''):
            h.update(bloque)
    return h.hexdigest()


def _extraer(zip_path, root):
    """Unpack a component zip over the setup folder. Every entry must stay inside it: a name that
    escapes (absolute, or with a '..' part) refuses the whole component before anything is written."""
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            partes = Path(info.filename).parts
            if Path(info.filename).is_absolute() or '..' in partes or not partes:
                raise ValueError(f'entrada fuera de la carpeta: {info.filename}')
        for info in z.infolist():
            destino = root.joinpath(*Path(info.filename).parts)
            if info.is_dir():
                destino.mkdir(parents=True, exist_ok=True)
                continue
            destino.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(destino, 'wb') as dst:
                shutil.copyfileobj(src, dst, 1 << 20)


class VentanaProgreso:
    """The small update window: what is coming, a bar over the total bytes, and Cancel. It exists only
    while an update is actually downloading or applying; with nothing to download it never appears. With a
    parent (the setup window, already open) it is its child; without one it is a window of its own."""

    def __init__(self, cat, tag, parent=None):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.cat = cat
        self.cancelado = False
        self.root = tk.Toplevel(parent) if parent is not None else tk.Tk()
        self.root.title(cat('upd.title'))
        self.root.resizable(False, False)
        self.root.protocol('WM_DELETE_WINDOW', self._cancelar)
        marco = ttk.Frame(self.root, padding=14)
        marco.grid()
        ttk.Label(marco, text=cat('upd.available', tag=tag), wraplength=460).grid(row=0, sticky='w')
        self.accion = ttk.Label(marco, text='', wraplength=460)
        self.accion.grid(row=1, sticky='w', pady=(8, 4))
        self.barra = ttk.Progressbar(marco, length=460, mode='determinate')
        self.barra.grid(row=2, sticky='we')
        self.boton = ttk.Button(marco, text=cat('upd.cancel'), command=self._cancelar)
        self.boton.grid(row=3, pady=(10, 0))
        self.root.update()

    def _cancelar(self):
        self.cancelado = True

    def fase(self, texto):
        self.accion.config(text=texto)
        self.root.update()
        return not self.cancelado

    def avance(self, hechos, total):
        self.barra.config(maximum=max(total, 1), value=min(hechos, total))
        self.root.update()
        return not self.cancelado

    def fallo(self, texto):
        """A failed update: say so and wait for Continue — the folder is untouched and the setup
        goes on as it is, but the player should know the update did not happen."""
        self.accion.config(text=texto)
        self.boton.config(text=self.cat('upd.continue'), command=self._seguir)
        self.esperando = True
        while getattr(self, 'esperando', False):
            self.root.update()
        self.root.destroy()

    def _seguir(self):
        self.esperando = False

    def cerrar(self):
        self.root.destroy()


class _SinVentana:
    """The progress sink when no window may open (tests): everything proceeds, nothing is shown."""

    cancelado = False

    def fase(self, texto):
        return True

    def avance(self, hechos, total):
        return True

    def fallo(self, texto):
        pass

    def cerrar(self):
        pass


def check_and_update(layout, lang='en', ventana=True, pre_release=None, parent=None):
    """Compare, download and apply. Returns RESTART when the python component waits staged for the
    launcher (the caller relaunches the setup instead of going on in this window), OK in every other case:
    up to date, updated, or not updatable from here."""
    root = Path(layout.root)
    if layout.dev or os.environ.get('TOTK_NO_AUTOUPDATE'):
        return OK
    try:
        texto_local = (root / 'manifiesto.json').read_text(encoding='utf-8')
    except OSError:
        _log(root, 'sin manifiesto.json: carpeta anterior a los componentes, no se comprueba')
        return OK   # a folder from before the components: nothing to compare against
    local = _manifiesto(texto_local)
    if local is None:
        _log(root, 'manifiesto.json no valido: no se comprueba')
        return OK
    canal = _canal(texto_local)
    origen_canal = 'manifiesto' if canal else None
    guardado = recent.read_pre_release() if pre_release is None else pre_release
    try:
        releases = _leer_json(API)
        if canal is None:
            # Built before the stamp: the VERSION commit may still prove the branch.
            canal = _canal_inferido(releases, root)
            origen_canal = 'commit de VERSION' if canal else None
        if canal is None:
            _log(root, 'canal desconocido (manifiesto sin sello y commit sin release propia): '
                       'no se actualiza para no cruzar de rama')
            return OK
        pre_release = guardado if guardado is not None else pre_release_default(canal)
        release = _elegir_release(releases, canal, pre_release)
        if release is None:
            _log(root, f'canal {canal} ({origen_canal}), pre-release '
                       f'{"si" if pre_release else "no"}'
                       f'{" (setup.json)" if guardado is not None else " (defecto del canal)"}: '
                       'ninguna release candidata de esta rama')
            return OK   # no release of this branch carries the components yet
        assets = {a['name']: a['browser_download_url'] for a in release.get('assets', [])}
        texto_remoto = _descargar_texto(assets['manifiesto.json'])
        remoto = _manifiesto(texto_remoto)
    except Exception as e:
        # No network or no answer (an HTTP 403 here is usually GitHub's unauthenticated rate
        # limit): the window opens as it is, and the log keeps the reason.
        _log(root, f'comprobacion fallida: {type(e).__name__} {e}')
        return OK
    canal_remoto = _canal(texto_remoto)
    if remoto is None or not (canal_remoto == canal
                              or (pre_release and canal == 'main' and canal_remoto in ('rerun2', 'rerun', 'dev'))):
        _log(root, f'candidata {release.get("tag_name")}: su manifiesto dice canal '
                   f'{canal_remoto}, no {canal}; rechazada')
        return OK   # the candidate's manifiesto must agree, or be the opted-in prerelease branch
    cambiados = [remoto[n] for n in COMPONENTES if remoto[n]['contenido'] != local[n]['contenido']]
    if not cambiados:
        _log(root, f'canal {canal} ({origen_canal}), pre-release '
                   f'{"si" if pre_release else "no"}: al dia con {release.get("tag_name")}')
        return OK
    if any(c['archivo'] not in assets for c in cambiados):
        _log(root, f'candidata {release.get("tag_name")}: faltan assets de componentes')
        return OK
    _log(root, f'canal {canal} ({origen_canal}), pre-release {"si" if pre_release else "no"}: '
               f'actualizando a {release.get("tag_name")} '
               f'({", ".join(c["nombre"] for c in cambiados)})')
    if any(c['nombre'] != 'python' for c in cambiados):
        # The codigo and compilador zips are LZMA (make_partes' PARTE_ZIP) and zipfile needs the
        # lzma module to open them; a Python without it skips the update whole rather than failing
        # halfway through an extraction. The python zip is deflate and would not need it.
        try:
            import lzma  # noqa: F401
        except ImportError:
            _log(root, 'actualizacion omitida: este Python no tiene el modulo lzma')
            return OK
    cat = Catalog(lang)
    progreso = _SinVentana()
    if ventana:
        try:
            progreso = VentanaProgreso(cat, release.get('tag_name', ''), parent)
        except Exception:
            progreso = _SinVentana()   # no window could open: update in silence rather than not at all
    staging = root / STAGING
    try:
        staging.mkdir(exist_ok=True)
        total = sum(c['bytes'] for c in cambiados)
        hechos = [0]
        for c in cambiados:
            progreso.fase(cat('upd.downloading', name=c['archivo'],
                              amount=amount(cat, hechos[0], total, 'bytes')))
            destino = staging / c['archivo']
            if not _descargar(assets[c['archivo']], destino, progreso, hechos, total):
                raise _Cancelado
            if destino.stat().st_size != c['bytes'] or _sha256(destino) != c['sha256']:
                raise ValueError(f"la descarga de {c['archivo']} no verifica")
        progreso.fase(cat('upd.applying'))
        queda_python = False
        for c in cambiados:
            if c['nombre'] == 'python':
                queda_python = True   # staged: the launcher applies it before python starts
                continue
            _extraer(staging / c['archivo'], root)
            (staging / c['archivo']).unlink()
        if queda_python:
            (staging / 'manifiesto-nuevo.json').write_text(texto_remoto, encoding='utf-8', newline='\n')
            (staging / 'aplicar.json').write_text('{}\n', encoding='utf-8', newline='\n')
            progreso.cerrar()
            _log(root, 'componente python en espera: el lanzador lo aplica al reiniciar')
            return RESTART
        (root / 'manifiesto.json').write_text(texto_remoto, encoding='utf-8', newline='\n')
        progreso.cerrar()
        _log(root, f'actualizado a {release.get("tag_name")}')
        return OK
    except _Cancelado:
        shutil.rmtree(staging, ignore_errors=True)
        progreso.cerrar()
        _log(root, 'actualizacion cancelada por el usuario')
        return OK
    except Exception as e:
        shutil.rmtree(staging, ignore_errors=True)
        _log(root, f'actualizacion fallida: {type(e).__name__} {e}')
        progreso.fallo(cat('upd.failed'))
        return OK


class _Cancelado(Exception):
    pass


def _descargar_texto(url):
    with urllib.request.urlopen(_peticion(url), timeout=TIMEOUT) as r:
        return r.read().decode('utf-8')


def relaunch(layout):
    """Start the setup launcher again (it applies the staged python component, then opens the new
    window) and return 0; None when there is no launcher to start, so the caller opens the window
    with what there is and the staged part waits for the next manual start."""
    exe = Path(layout.root) / 'TotK-Setup.exe'
    if not exe.is_file():
        return None
    subprocess.Popen([str(exe)], cwd=str(layout.root),
                     creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0) if sys.platform == 'win32' else 0)
    return 0
