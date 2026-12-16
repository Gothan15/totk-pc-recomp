"""Split an assembled release folder into the self-update parts, beside the full zip.

    python tools/make_partes.py --carpeta build/release/TotK-Setup --dest build/release

Run after tools/make_release.py has assembled the folder. Writes, into --dest:

    TotK-Setup-main-windows.zip   the whole folder, as upstream's --zip would carry it
    TotK-Setup-python.zip         one zip per self-update component (see below)
    TotK-Setup-compilador.zip
    TotK-Setup-codigo.zip
    manifiesto.json               each part's hash and size, and each component's content hash

The component split follows the Astral Chain fork's self-update format (formato 1): the folder is
split into what changes nearly every release and what almost never does, so an installed setup can
download only the parts that changed. Top folder python/ is the component python, llvm/ is
compilador and everything else is codigo. manifiesto.json is also written INTO the folder before
the full zip is made, so the full zip carries it and an installed setup knows its own components.

The manifiesto also carries 'canal': the branch this build came from (GITHUB_REF_NAME in the
Setup workflow — rerun, dev or main; 'local' outside it). installer/selfupdate.py only ever
updates a setup from the newest release of that same branch, so a rerun/dev setup (prerelease
channel) never crosses to the stable main Latest, nor the reverse.

Every zip is deterministic (1980 timestamps, sorted entries): two builds of the same sources agree
byte for byte. Compression is LZMA at level 9, except the python component, which stays deflate:
a launcher that unpacks python before any Python exists cannot be counted on to open LZMA (the
same reasoning as the Astral Chain fork; its python part would gain only a few MB anyway).
"""

import argparse
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository root, for installer.channels
from installer.channels import CHANNELS  # noqa: E402

# The self-update components: top folder -> component; the rest is 'codigo'.
PARTE_DE_CARPETA = {'python': 'python', 'llvm': 'compilador'}
PARTES_ORDEN = ('python', 'compilador', 'codigo')
# Each component's zip compression: LZMA except python (see the docstring).
PARTE_ZIP = {'python': zipfile.ZIP_DEFLATED, 'compilador': zipfile.ZIP_LZMA, 'codigo': zipfile.ZIP_LZMA}
# Top folders that belong to no component: the updater's own scratch and staging folders.
SIN_COMPONENTE = ('temp', 'actualizacion')
# The release branches a manifiesto may stamp as its channel (installer/channels.py, the one
# definition the updaters read); anything else is a local build.
CANALES = CHANNELS


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def mib(n):
    return f'{n / 1048576:.1f} MiB'


def _contenido(files):
    """A component's content hash: SHA-256 over its sorted 'path\\0file-hash\\n' lines. It depends on the
    files alone, not on the zip's bytes, so two builds of the same sources agree on it."""
    h = hashlib.sha256()
    for rel, p in files:
        h.update(rel.encode('utf-8'))
        h.update(b'\0')
        h.update(sha256_file(p).encode())
        h.update(b'\n')
    return h.hexdigest()


def _escribe_zip(entries, path, metodo):
    """One deterministic zip: entries are (arcname, source path), written sorted, 1980 timestamps."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, 'w', metodo, compresslevel=9) as z:
        for arc, p in sorted(entries):
            info = zipfile.ZipInfo(arc, (1980, 1, 1, 0, 0, 0))
            info.compress_type = metodo
            info.external_attr = 0o644 << 16
            z.writestr(info, p.read_bytes(), compresslevel=9)
    print(f'{path}: {mib(path.stat().st_size)}')


def main():
    ap = argparse.ArgumentParser(description='Split an assembled TotK-Setup folder into self-update parts.')
    ap.add_argument('--carpeta', default='build/release/TotK-Setup',
                    help='the assembled release folder (tools/make_release.py --out)')
    ap.add_argument('--dest', default='build/release', help='where the zips and manifiesto.json go')
    args = ap.parse_args()

    out = Path(args.carpeta)
    dest = Path(args.dest)
    if not out.is_dir():
        raise SystemExit(f'{out} does not exist: run tools/make_release.py --out {out} first')

    # Group the folder's files by component. manifiesto.json itself, the updater's scratch folders
    # and __pycache__ belong to no component.
    grupos = {nombre: [] for nombre in PARTES_ORDEN}
    for p in sorted(out.rglob('*')):
        if not p.is_file():
            continue
        rel = p.relative_to(out)
        if rel.parts[0] in SIN_COMPONENTE or rel.as_posix() == 'manifiesto.json' \
                or '__pycache__' in rel.parts:
            continue
        grupos[PARTE_DE_CARPETA.get(rel.parts[0], 'codigo')].append((rel.as_posix(), p))

    # One zip per component, with the paths as they hang from the release folder and without the
    # wrapping folder: a part unpacks over an installed folder.
    componentes = []
    for nombre in PARTES_ORDEN:
        files = grupos[nombre]
        zp = dest / f'{out.name}-{nombre}.zip'
        _escribe_zip(files, zp, PARTE_ZIP[nombre])
        componentes.append({'nombre': nombre, 'archivo': zp.name, 'sha256': sha256_file(zp),
                            'bytes': zp.stat().st_size, 'contenido': _contenido(files)})

    # The manifest carries each zip's hash and size (to verify a download), each component's
    # content hash (to decide whether it changed at all) and the channel branch it was built
    # from, so the self-update never crosses branches (installer/selfupdate.py).
    canal = os.environ.get('GITHUB_REF_NAME')
    canal = canal if canal in CANALES else 'local'
    texto = json.dumps({'formato': 1, 'canal': canal, 'componentes': componentes},
                       indent=1, ensure_ascii=False) + '\n'
    (out / 'manifiesto.json').write_text(texto, encoding='utf-8', newline='\n')
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'manifiesto.json').write_text(texto, encoding='utf-8', newline='\n')
    print(f'manifiesto.json: {len(componentes)} componentes, canal {canal}')

    # The full zip last, once manifiesto.json is in the folder: every file under the folder's own
    # name, LZMA like upstream's release zip.
    entries = []
    for p in sorted(out.rglob('*')):
        if not p.is_file():
            continue
        rel = p.relative_to(out)
        if rel.parts[0] in SIN_COMPONENTE or '__pycache__' in rel.parts:
            continue
        entries.append(((Path(out.name) / rel).as_posix(), p))
    _escribe_zip(entries, dest / f'{out.name}-main-windows.zip', zipfile.ZIP_LZMA)


if __name__ == '__main__':
    main()
