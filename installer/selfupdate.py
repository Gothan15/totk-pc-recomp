"""The setup updating itself from the project's GitHub releases (tools/make_partes.py).

A release publishes, beside the full zip as always, one zip per component — 'python' (python/), the
'compilador' (llvm/) and 'codigo' (everything else) — and manifiesto.json with each zip's hash and
size and each component's content hash. The window runs this module before it opens (installer/gui.py):
it compares the folder's own manifiesto.json with the newest release of its own branch and downloads,
verifies and unpacks only the components whose content hash changed. Nothing is applied until every
download has verified. A cancelled or failed update is not forgotten and never counted as installed:
the staging folder keeps a journal (estado.json), the verified component zips and any partial
download (.part), and manifiesto.json is only replaced once every component has been applied (or,
for python, staged for the launcher). The next start detects the journal and resumes — partial
downloads continue with an HTTP Range request, verified zips are not downloaded again, and an
interrupted application is simply applied again from those zips. Anything that does not verify
(a journal for another release, a corrupt or oversized partial, a zip whose hash mismatches) is
discarded and that component, or the whole update, starts again from zero.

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
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from . import recent
from .guilogic import Catalog, amount

API = 'https://api.github.com/repos/Gothan15/totk-pc-recomp/releases?per_page=100'
CANALES = ('rerun', 'dev', 'main')   # the release branches; main is stable, the rest prerelease
COMPONENTES = ('python', 'compilador', 'codigo')
STAGING = 'actualizacion'      # the staging folder inside the setup folder
JOURNAL = 'estado.json'        # in staging: which update was in progress, and in which phase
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
    return canal in ('rerun', 'dev')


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
        m = re.fullmatch(r'(rerun|dev|main)-\d{4}-\d{2}-\d{2}-\d{4}',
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
        m = re.fullmatch(r'(rerun|dev|main)-(\d{4})-(\d{2})-(\d{2})-(\d{4})',
                         release.get('tag_name') or '')
        if not m or release.get('draft'):
            continue
        rama = m.group(1)
        if rama != canal and not (pre_release and canal == 'main' and rama in ('rerun', 'dev')):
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


def _escribir_atomico(path, texto):
    """Write texto to path through a temporary name, so a cancel or a crash never leaves half a
    manifiesto or journal under the real name."""
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(texto, encoding='utf-8', newline='\n')
    os.replace(tmp, path)


def _journal_guardar(staging, tag, fase, cambiados):
    datos = {'formato': 1, 'tag': tag, 'fase': fase,
             'componentes': {c['nombre']: {k: c[k] for k in ('archivo', 'sha256', 'bytes', 'contenido')}
                             for c in cambiados}}
    _escribir_atomico(staging / JOURNAL, json.dumps(datos, indent=1, ensure_ascii=False) + '\n')


def _journal_valido(staging, tag, cambiados):
    """True when staging's journal is this very update (same release, same changed components with
    the same hashes), so what it holds may be resumed. A missing journal is not corruption — a
    staging folder from before journals, or one the launcher half-applied, is inspected file by
    file instead — but a journal that is unreadable or names another update condemns the folder."""
    try:
        texto = (staging / JOURNAL).read_text(encoding='utf-8')
    except OSError:
        return None
    try:
        datos = json.loads(texto)
        esperado = {c['nombre']: {k: c[k] for k in ('archivo', 'sha256', 'bytes', 'contenido')}
                    for c in cambiados}
        return datos.get('formato') == 1 and datos.get('tag') == tag \
            and datos.get('componentes') == esperado
    except (ValueError, AttributeError):
        return False


def _zip_valido(path, componente):
    try:
        return path.stat().st_size == componente['bytes'] and _sha256(path) == componente['sha256']
    except OSError:
        return False


def _preparar_staging(root, tag, cambiados):
    """The staging folder ready for this update, keeping whatever a cancelled or failed earlier
    attempt left that still verifies: a whole zip that hashes right is kept, a partial download
    (.part) no bigger than its zip is kept to resume, and everything else — another release's
    journal, a corrupt zip, an oversized partial, stray markers — is discarded so that part
    starts from zero. Returns the folder."""
    staging = root / STAGING
    if staging.is_dir() and _journal_valido(staging, tag, cambiados) is False:
        _log(root, 'actualizacion incompleta de otra version o con el diario corrupto: '
                   'se descarta y se empieza de cero')
        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(exist_ok=True)
    esperados = {}
    for c in cambiados:
        esperados[c['archivo']] = c
        esperados[c['archivo'] + '.part'] = c
    for entrada in list(staging.iterdir()):
        componente = esperados.get(entrada.name)
        if componente is None:
            # aplicar.json / manifiesto-nuevo.json of an attempt whose python zip is gone or whose
            # release was superseded, and any other stray: the marker must never bless an update
            # this run has not verified, so it goes; it is rewritten when python is staged again.
            if entrada.is_dir():
                shutil.rmtree(entrada, ignore_errors=True)
            else:
                entrada.unlink(missing_ok=True)
        elif entrada.name.endswith('.part'):
            if entrada.stat().st_size > componente['bytes']:
                _log(root, f'descarga parcial de {componente["archivo"]} corrupta '
                           f'(mas grande que el zip): se empieza de cero')
                entrada.unlink(missing_ok=True)
        elif not _zip_valido(entrada, componente):
            _log(root, f'zip de {componente["archivo"]} corrupto en la carpeta de actualizacion: '
                       'se descarta y se descarga de cero')
            entrada.unlink(missing_ok=True)
            (staging / (componente['archivo'] + '.part')).unlink(missing_ok=True)
    return staging


def _descargar(url, destino, progreso, hechos, total, esperado=None):
    """Stream url into destino, counting its bytes into the window's progress (hechos of total so
    far, across every component). The bytes land in destino's .part first: a cancel keeps the
    partial, the next attempt resumes it with a Range request (a server that ignores the range
    restarts that file, and the progress with it), and only a complete download takes destino's
    name. False when the window's Cancel was pressed; a truncated stream raises, leaving the
    partial in place to resume."""
    parte = destino.with_name(destino.name + '.part')
    for intento in range(2):
        ya = parte.stat().st_size if parte.is_file() else 0
        if esperado is not None and ya > esperado:
            parte.unlink(missing_ok=True)
            ya = 0
        peticion = _peticion(url)
        if ya:
            peticion.add_header('Range', f'bytes={ya}-')
        try:
            respuesta = urllib.request.urlopen(peticion, timeout=TIMEOUT)
        except urllib.error.HTTPError as e:
            if e.code == 416 and ya and esperado is not None and ya == esperado:
                os.replace(parte, destino)   # the partial was already the whole file
                return True
            if e.code == 416 and ya and intento == 0:
                parte.unlink(missing_ok=True)   # the server will not resume this partial: from zero
                continue
            raise
        with respuesta:
            estado = getattr(respuesta, 'status', 200)
            cabecera = respuesta.headers.get('Content-Range', '') if respuesta.headers else ''
            if ya and not (estado == 206 and cabecera.startswith(f'bytes {ya}-')):
                ya = 0   # the range was ignored or answered for another offset: this file from zero
            hechos[0] += ya
            escritos = ya
            with open(parte, 'ab' if ya else 'wb') as f:
                while True:
                    bloque = respuesta.read(1 << 18)
                    if not bloque:
                        break
                    f.write(bloque)
                    escritos += len(bloque)
                    hechos[0] += len(bloque)
                    if esperado is not None and escritos > esperado:
                        raise ValueError(f'la descarga de {destino.name} es mas grande que el zip')
                    if not progreso.avance(hechos[0], total):
                        return False
        if esperado is not None and parte.stat().st_size != esperado:
            raise ConnectionError(f'la descarga de {destino.name} quedo incompleta '
                                  f'({parte.stat().st_size} de {esperado} bytes)')
        os.replace(parte, destino)
        return True
    return False


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for bloque in iter(lambda: f.read(1 << 20), b''):
            h.update(bloque)
    return h.hexdigest()


def _extraer(zip_path, root, progreso=None):
    """Unpack a component zip over the setup folder. Every entry must stay inside it: a name that
    escapes (absolute, or with a '..' part) refuses the whole component before anything is written.
    The window's Cancel is honoured between entries: it raises _Cancelado with some files already
    replaced, which is safe only because manifiesto.json has not moved yet and the journal plus
    the kept zip make the next start apply the whole component again."""
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            partes = Path(info.filename).parts
            if Path(info.filename).is_absolute() or '..' in partes or not partes:
                raise ValueError(f'entrada fuera de la carpeta: {info.filename}')
        for info in z.infolist():
            if progreso is not None and progreso.cancelado:
                raise _Cancelado
            destino = root.joinpath(*Path(info.filename).parts)
            if info.is_dir():
                destino.mkdir(parents=True, exist_ok=True)
                continue
            destino.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(destino, 'wb') as dst:
                shutil.copyfileobj(src, dst, 1 << 20)


class VentanaProgreso:
    """The small update window: what is coming, a bar over the total bytes, and Cancel. It exists only
    while an update is actually downloading or applying; with nothing to download it never appears."""

    def __init__(self, cat, tag):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.cat = cat
        self.cancelado = False
        self.root = tk.Tk()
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
        """A failed update: say so and wait for Continue — manifiesto.json still names the old
        release and the verified progress stays staged for the next start, but the player should
        know the update did not finish."""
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


def check_and_update(layout, lang='en', ventana=True, pre_release=None):
    """Compare, download and apply. Returns RESTART when the python component waits staged for the
    launcher (the caller relaunches the setup and does not open the window), OK in every other case:
    up to date, updated, or not updatable from here."""
    root = Path(layout.root)
    if layout.dev or os.environ.get('TOTK_NO_AUTOUPDATE'):
        return OK
    staging = root / STAGING
    if (staging / JOURNAL).is_file() or (staging / 'aplicar.json').is_file():
        # An earlier attempt was cancelled, failed or interrupted: it is resumed or redone below,
        # never counted as installed — manifiesto.json only moves at the very end of an update.
        _log(root, 'actualizacion incompleta detectada en la carpeta de actualizacion: '
                   'se recupera o se empieza de cero, no se da por instalada')
    try:
        texto_local = (root / 'manifiesto.json').read_text(encoding='utf-8')
    except OSError:
        texto_local = ''
    local = _manifiesto(texto_local) if texto_local else None
    if local is None:
        # A missing or corrupt manifiesto no longer ends the check forever: with the branch proved
        # by the VERSION commit, every component counts as changed and the update rewrites it.
        # Without that proof it still fails closed below, as a folder from before the components.
        _log(root, 'manifiesto.json ausente o no valido: se intentara repararlo desde cero '
                   'si el commit de VERSION prueba la rama')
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
                              or (pre_release and canal == 'main' and canal_remoto in ('rerun', 'dev'))):
        _log(root, f'candidata {release.get("tag_name")}: su manifiesto dice canal '
                   f'{canal_remoto}, no {canal}; rechazada')
        return OK   # the candidate's manifiesto must agree, or be the opted-in prerelease branch
    cambiados = [remoto[n] for n in COMPONENTES
                 if local is None or remoto[n]['contenido'] != local[n]['contenido']]
    if not cambiados:
        if staging.is_dir():
            # manifiesto.json already names this release, so a staging folder left behind is the
            # remains of the update that installed it (the launcher moved the manifiesto and died
            # before cleaning up, or python was staged and applied): it is finished, not pending.
            shutil.rmtree(staging, ignore_errors=True)
            _log(root, 'restos de la actualizacion ya instalada retirados')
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
            progreso = VentanaProgreso(cat, release.get('tag_name', ''))
        except Exception:
            progreso = _SinVentana()   # no window could open: update in silence rather than not at all
    try:
        staging = _preparar_staging(root, release.get('tag_name'), cambiados)
        _journal_guardar(staging, release.get('tag_name'), 'descargando', cambiados)
        total = sum(c['bytes'] for c in cambiados)
        hechos = [0]
        for c in cambiados:
            destino = staging / c['archivo']
            if _zip_valido(destino, c):
                hechos[0] += c['bytes']   # recovered from the cancelled attempt: not downloaded again
                _log(root, f'{c["archivo"]} ya estaba descargado y verifica: se recupera')
                continue
            base = hechos[0]
            for intento in range(2):
                hechos[0] = base
                if not progreso.fase(cat('upd.downloading', name=c['archivo'],
                                         amount=amount(cat, hechos[0], total, 'bytes'))):
                    raise _Cancelado
                try:
                    descargado = _descargar(assets[c['archivo']], destino, progreso, hechos, total,
                                            esperado=c['bytes'])
                except ValueError:
                    if intento:
                        raise
                    _log(root, f'la descarga de {c["archivo"]} es mas grande que el zip: '
                               'se descarta y se descarga de cero')
                    (staging / (c['archivo'] + '.part')).unlink(missing_ok=True)
                    continue
                if not descargado:
                    raise _Cancelado
                if _zip_valido(destino, c):
                    break
                # A complete download that does not hash right is corrupt — a resumed partial with
                # a wrong prefix lands here too: discard it and take this component from zero once.
                _log(root, f'la descarga de {c["archivo"]} no verifica: se descarta y se '
                           'descarga de cero')
                destino.unlink(missing_ok=True)
                (staging / (c['archivo'] + '.part')).unlink(missing_ok=True)
                if intento:
                    raise ValueError(f"la descarga de {c['archivo']} no verifica")
        _journal_guardar(staging, release.get('tag_name'), 'aplicando', cambiados)
        if not progreso.fase(cat('upd.applying')):
            raise _Cancelado
        queda_python = False
        for c in cambiados:
            if c['nombre'] == 'python':
                queda_python = True   # staged: the launcher applies it before python starts
                continue
            try:
                _extraer(staging / c['archivo'], root, progreso)
            except (zipfile.BadZipFile, ValueError):
                # The zip verified by hash yet will not unpack: it is corrupt in a way the hash
                # cannot see, so it goes and the next start downloads it from zero and reapplies.
                (staging / c['archivo']).unlink(missing_ok=True)
                _journal_guardar(staging, release.get('tag_name'), 'descargando', cambiados)
                raise
            # The zip stays until manifiesto.json moves: a cancel or crash from here on reapplies
            # from it instead of downloading again, and never counts as installed meanwhile.
        if queda_python:
            _escribir_atomico(staging / 'manifiesto-nuevo.json', texto_remoto)
            _journal_guardar(staging, release.get('tag_name'), 'esperando-python', cambiados)
            _escribir_atomico(staging / 'aplicar.json', '{}\n')   # the marker goes last
            progreso.cerrar()
            _log(root, 'componente python en espera: el lanzador lo aplica al reiniciar')
            return RESTART
        _escribir_atomico(root / 'manifiesto.json', texto_remoto)
        shutil.rmtree(staging, ignore_errors=True)
        progreso.cerrar()
        _log(root, f'actualizado a {release.get("tag_name")}')
        return OK
    except _Cancelado:
        # The journal, the verified zips and the partial download stay: the next start resumes
        # where this one stopped, and manifiesto.json still names the old release.
        progreso.cerrar()
        _log(root, 'actualizacion cancelada por el usuario: el progreso queda guardado '
                   'para recuperarlo al abrir de nuevo, sin darla por instalada')
        return OK
    except Exception as e:
        _log(root, f'actualizacion fallida: {type(e).__name__} {e}; el progreso verificado '
                   'queda guardado para el proximo intento, sin darla por instalada')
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
