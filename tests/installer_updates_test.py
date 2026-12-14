"""Offline tests of the Setup download and handoff. Run with python tests/installer_updates_test.py."""
import hashlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from installer import selfupdate, updates  # noqa: E402


def release(tag, data=b'example', commit='f' * 40, prerelease=None):
    asset = dict(size=len(data), digest='sha256:' + hashlib.sha256(data).hexdigest())
    if prerelease is None:  # rerun/dev publish as prereleases, main as the stable Latest
        prerelease = not tag.startswith('main-')
    return dict(tag_name=tag, prerelease=prerelease, draft=False, body='### Changes\r\n**Fixed**',
                target_commitish=commit,
                assets=[dict(asset, name='TotK-Setup-main-windows.zip')])


def package(name='Setup/TotK-Setup.exe'):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr(name, b'test')
    return archive.getvalue()


class Updates(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / 'install folder'
        (self.folder / 'build-cache').mkdir(parents=True)
        self.result = self.folder / 'status'
        self.launch = self.enterContext(patch.object(updates.subprocess, 'Popen'))
        self.fetch = self.enterContext(patch.object(updates.urllib.request, 'urlopen'))
        self.enterContext(patch.object(updates, 'WIN', True))

    def request(self, releases, action='check', payload=b'', current='0.5.3-rc3+abcd1234',
                channel='stable'):
        self.fetch.side_effect = [io.BytesIO(json.dumps(releases).encode()), io.BytesIO(payload)]
        updates.run(self.folder, current, channel, '123', action, self.result)
        return self.result.read_text(encoding='utf-8').splitlines()

    def test_channels(self):
        # A rerun build (its own release is listed, commit abcd1234) sees only newer rerun
        # prereleases: never dev, never main, whatever channel the menu saved.
        own = release('rerun-2026-12-12-2205', commit='abcd1234' + '0' * 32)
        releases = [release('main-2026-12-13-1200'), release('dev-2026-12-13-1100'),
                    release('rerun-2026-12-13-0900'), dict(release('rerun-2026-12-13-1000'), draft=True),
                    dict(release('rerun-2026-12-13-1030'), assets=[]),
                    release('v0.5.3'),  # an upstream-style tag is never offered
                    own, release('rerun-2026-12-12-2000')]
        for channel in ('stable', 'preview'):
            self.assertEqual(self.request(releases, channel=channel),
                             ['available', 'rerun-2026-12-13-0900', '0', 'Changes', 'Fixed'])
        # Nothing newer on its own branch: current, even with newer dev/main releases listed.
        self.assertEqual(self.request([release('dev-2026-12-13-1100'),
                                       release('main-2026-12-13-1200'), own])[0], 'current')
        # A legacy rerun release published before the prerelease policy (full flag) still counts.
        legacy = release('rerun-2026-12-13-0900', prerelease=False)
        self.assertEqual(updates.select([legacy, own], '0.5.3-rc3+abcd1234', 'stable')[0],
                         'rerun-2026-12-13-0900')
        # A main build sees only newer stable main, in both channels; a main tag marked
        # prerelease is not stable and is never offered.
        own_main = release('main-2026-12-12-2205', commit='abcd1234' + '0' * 32)
        releases = [release('rerun-2026-12-13-1200'), release('dev-2026-12-13-1100'),
                    release('main-2026-12-13-1000', prerelease=True),
                    release('main-2026-12-13-0900'), own_main]
        for channel in ('stable', 'preview'):
            self.assertEqual(self.request(releases, channel=channel)[1], 'main-2026-12-13-0900')
        # Own release not listed: stable means main only, preview the prerelease branches.
        releases = [release('dev-2026-12-13-1100'), release('main-2026-12-12-0900')]
        self.assertEqual(self.request(releases, channel='stable')[1], 'main-2026-12-12-0900')
        self.assertEqual(self.request(releases, channel='preview')[1], 'dev-2026-12-13-1100')
        # Own release not listed but the kit's manifiesto names the branch: that branch only,
        # even in stable (which alone would offer main over a rerun build).
        releases = [release('main-2026-12-13-1200'), release('dev-2026-12-13-1100'),
                    release('rerun-2026-12-13-0900')]
        self.assertEqual(
            updates.select(releases, '0.5.3-rc3+abcd1234', 'stable', canal='rerun')[0],
            'rerun-2026-12-13-0900')
        self.assertIsNone(updates.select([own], '0.5.3-rc3+abcd1234', 'preview'))
        self.launch.assert_not_called()

    def test_selfupdate_channel(self):
        # The Setup self-update picks the newest release of its own stamped branch only:
        # a rerun Setup never takes the stable Latest (main) or a dev prerelease.
        def rel(tag, prerelease=None):
            if prerelease is None:
                prerelease = not tag.startswith('main-')
            return dict(tag_name=tag, prerelease=prerelease, draft=False,
                        assets=[dict(name='manifiesto.json', browser_download_url='x')])
        releases = [rel('main-2026-12-13-1200'), rel('dev-2026-12-13-1100'),
                    rel('rerun-2026-12-13-0900'), rel('rerun-2026-12-12-2205'),
                    dict(rel('rerun-2026-12-13-1000'), draft=True),
                    rel('main-2026-12-13-1300', prerelease=True)]
        self.assertEqual(selfupdate._elegir_release(releases, 'rerun')['tag_name'],
                         'rerun-2026-12-13-0900')
        self.assertEqual(selfupdate._elegir_release(releases, 'main')['tag_name'],
                         'main-2026-12-13-1200')
        self.assertIsNone(selfupdate._elegir_release(releases, 'local'))
        self.assertEqual(selfupdate._canal('{"canal": "rerun"}'), 'rerun')
        self.assertIsNone(selfupdate._canal('{"formato": 1}'))  # no stamp: inferred below
        self.assertIsNone(selfupdate._canal('not json'))
        # A manifiesto from before the stamp: the VERSION commit proves the branch when exactly
        # one branch's release carries it, and proves nothing when two do or none does.
        (self.folder / 'VERSION').write_text('0.5.3-rc3+abcd1234\n', encoding='utf-8')
        propias = [dict(rel('rerun-2026-12-12-2240'), target_commitish='abcd1234' + '0' * 32),
                   dict(rel('dev-2026-12-12-1618'), target_commitish='f' * 40)]
        self.assertEqual(selfupdate._canal_inferido(propias, self.folder), 'rerun')
        ambiguas = propias + [dict(rel('dev-2026-12-12-2205'),
                                   target_commitish='abcd1234' + '0' * 32)]
        self.assertIsNone(selfupdate._canal_inferido(ambiguas, self.folder))
        self.assertIsNone(selfupdate._canal_inferido(propias[1:], self.folder))

    def test_windows(self):
        data = package()
        tag = 'rerun-2026-12-13-0900'
        own = release('rerun-2026-12-12-2205', commit='abcd1234' + '0' * 32)
        self.assertEqual(self.request([release(tag, data), own], tag, data), ['ready', tag, '100'])
        setup, *args = self.launch.call_args.args[0]
        self.assertEqual(setup.read_bytes(), b'test')
        self.assertEqual(args, ['--self-update', self.folder, '--wait-pid', '123'])
        self.assertTrue(self.fetch.call_args.args[0].endswith('/rerun-2026-12-13-0900/TotK-Setup-main-windows.zip'))

    def test_linux(self):
        tag = 'dev-2026-12-12-1618'
        with patch.object(updates, 'WIN', False):
            self.assertIsNone(updates.select([release(tag)], '0.5.3-rc3+abcd1234', 'preview'))

    def test_bad_download(self):
        tag = 'rerun-2026-12-13-0900'
        data = package()
        own = release('rerun-2026-12-12-2205', commit='abcd1234' + '0' * 32)
        for bad in (data[:-1], data + b'x', b'x' + data[1:]):
            self.assertEqual(self.request([release(tag, data), own], tag, bad)[0], 'failed')
        unsafe = package('../outside.exe')
        self.assertEqual(self.request([release(tag, unsafe), own], tag, unsafe)[0], 'failed')
        self.assertEqual(self.request([release('rerun-2026-12-13-1618'), own], tag)[0], 'failed')
        self.launch.assert_not_called()

    def test_offline(self):
        self.fetch.side_effect = TimeoutError
        updates.run(self.folder, '0.5.3-rc3+abcd1234', 'stable', '123', 'check', self.result)
        self.assertEqual(self.result.read_bytes(), b'failed\n\n0\n')
        self.launch.assert_not_called()


def component_zip(entries):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_STORED) as z:
        for name, data in entries.items():
            z.writestr(name, data)
    return archive.getvalue()


class FakeResponse:
    def __init__(self, data, status=200, headers=None):
        self.data, self.status, self.headers, self.pos = data, status, headers or {}, 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, size):
        chunk = self.data[self.pos:self.pos + size]
        self.pos += len(chunk)
        return chunk


class SelfUpdateRecovery(unittest.TestCase):
    """A cancelled Setup self-update keeps its verified progress and resumes; a corrupt piece
    starts from zero; manifiesto.json never moves before the update really finished."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'setup'
        self.root.mkdir(parents=True)
        self.payloads = {
            'TotK-Setup-python.zip': component_zip({'python/python.txt': b'new python'}),
            'TotK-Setup-compilador.zip': component_zip({'llvm/clang.txt': b'new clang'}),
            'TotK-Setup-codigo.zip': component_zip(
                {'installer/gui.py': b'new gui', 'codigo/big.bin': bytes(range(256)) * 3000}),
        }
        componentes = []
        for nombre in selfupdate.COMPONENTES:
            archivo = f'TotK-Setup-{nombre}.zip'
            data = self.payloads[archivo]
            componentes.append(dict(nombre=nombre, archivo=archivo,
                                    sha256=hashlib.sha256(data).hexdigest(), bytes=len(data),
                                    contenido=f'new-{nombre}'))
        self.remoto = json.dumps({'formato': 1, 'canal': 'rerun', 'componentes': componentes}) + '\n'
        local = [dict(c, contenido=f'old-{c["nombre"]}') for c in componentes]
        self.local = json.dumps({'formato': 1, 'canal': 'rerun', 'componentes': local}) + '\n'
        (self.root / 'manifiesto.json').write_text(self.local, encoding='utf-8')
        (self.root / 'VERSION').write_text('0.5.3+abcd1234\n', encoding='utf-8')
        self.tag = 'rerun-2026-12-14-1800'
        self.release = dict(
            tag_name=self.tag, prerelease=True, draft=False,
            target_commitish='abcd1234' + '0' * 32,
            assets=[dict(name='manifiesto.json', browser_download_url='https://example/manifiesto.json')]
            + [dict(name=name, browser_download_url=f'https://example/{name}')
               for name in self.payloads])
        self.requests = []
        self.windows = []
        self.cancel_after = None
        self.cancel_on_apply = False
        test = self

        class FakeWindow:
            def __init__(self, cat, tag):
                self.cancelado = False
                test.windows.append(self)

            def fase(self, texto):
                if test.cancel_on_apply and 'Applying' in texto:
                    self.cancelado = True
                return True

            def avance(self, hechos, total):
                if test.cancel_after is not None and hechos >= test.cancel_after:
                    self.cancelado = True
                    return False
                return True

            def fallo(self, texto):
                raise AssertionError(f'update reported failure: {texto}')

            def cerrar(self):
                pass

        def urlopen(request, timeout=None):
            name = request.full_url.rsplit('/', 1)[-1]
            rango = request.get_header('Range')
            test.requests.append((name, rango))
            data = test.payloads[name]
            if rango:
                start = int(rango.removeprefix('bytes=').removesuffix('-'))
                return FakeResponse(data[start:], 206,
                                    {'Content-Range': f'bytes {start}-{len(data) - 1}/{len(data)}'})
            return FakeResponse(data)

        self.enterContext(patch.object(selfupdate, '_leer_json', return_value=[self.release]))
        self.enterContext(patch.object(selfupdate, '_descargar_texto', return_value=self.remoto))
        self.enterContext(patch.object(selfupdate, 'VentanaProgreso', FakeWindow))
        self.enterContext(patch.object(selfupdate.urllib.request, 'urlopen', side_effect=urlopen))
        self.layout = types.SimpleNamespace(root=self.root, dev=False)
        self.staging = self.root / selfupdate.STAGING

    def run_update(self):
        return selfupdate.check_and_update(self.layout, 'en', ventana=True, pre_release=True)

    def test_cancelled_download_resumes_and_is_not_installed(self):
        small = len(self.payloads['TotK-Setup-python.zip']) \
            + len(self.payloads['TotK-Setup-compilador.zip'])
        self.cancel_after = small + 300_000
        self.assertEqual(self.run_update(), selfupdate.OK)
        # Not installed: manifiesto still old, journal and partial kept for the next start.
        self.assertEqual((self.root / 'manifiesto.json').read_text(encoding='utf-8'), self.local)
        self.assertTrue((self.staging / selfupdate.JOURNAL).is_file())
        parte = self.staging / 'TotK-Setup-codigo.zip.part'
        self.assertTrue(0 < parte.stat().st_size < len(self.payloads['TotK-Setup-codigo.zip']))
        kept = parte.stat().st_size

        self.cancel_after = None
        self.requests.clear()
        self.assertEqual(self.run_update(), selfupdate.RESTART)   # python staged for the launcher
        # Only the interrupted component was fetched, resuming from the kept bytes.
        self.assertEqual(self.requests, [('TotK-Setup-codigo.zip', f'bytes={kept}-')])
        self.assertEqual((self.root / 'installer' / 'gui.py').read_bytes(), b'new gui')
        self.assertEqual((self.root / 'manifiesto.json').read_text(encoding='utf-8'), self.local)
        self.assertTrue((self.staging / 'aplicar.json').is_file())

        # The launcher applied python and moved the manifiesto, then died before cleaning up:
        # the next start recognises the finished update and removes the remains.
        os.replace(self.staging / 'manifiesto-nuevo.json', self.root / 'manifiesto.json')
        (self.staging / 'aplicar.json').unlink()
        (self.staging / 'TotK-Setup-python.zip').unlink()
        self.requests.clear()
        self.assertEqual(self.run_update(), selfupdate.OK)
        self.assertEqual(self.requests, [])
        self.assertFalse(self.staging.exists())

    def test_corrupt_pieces_start_from_zero(self):
        cambiados = [selfupdate._manifiesto(self.remoto)[n] for n in selfupdate.COMPONENTES]
        self.staging.mkdir()
        selfupdate._journal_guardar(self.staging, self.tag, 'descargando', cambiados)
        # A corrupt whole zip, an oversized partial, a partial with a wrong prefix, and a legacy
        # marker whose python zip is gone: none of it may be trusted or counted as installed.
        python = self.payloads['TotK-Setup-python.zip']
        (self.staging / 'TotK-Setup-python.zip').write_bytes(b'x' * len(python))
        (self.staging / 'TotK-Setup-compilador.zip.part').write_bytes(
            b'x' * (len(self.payloads['TotK-Setup-compilador.zip']) + 1))
        (self.staging / 'TotK-Setup-codigo.zip.part').write_bytes(b'x' * 100_000)
        (self.staging / 'aplicar.json').write_text('{}\n', encoding='utf-8')
        (self.staging / 'manifiesto-nuevo.json').write_text('corrupt', encoding='utf-8')

        self.assertEqual(self.run_update(), selfupdate.RESTART)
        codigo = [rango for name, rango in self.requests if name == 'TotK-Setup-codigo.zip']
        self.assertEqual(codigo, ['bytes=100000-', None])   # resumed, hash failed, redone from zero
        self.assertTrue(selfupdate._zip_valido(self.staging / 'TotK-Setup-python.zip', cambiados[0]))
        self.assertEqual((self.staging / 'manifiesto-nuevo.json').read_text(encoding='utf-8'),
                         self.remoto)
        self.assertEqual((self.root / 'manifiesto.json').read_text(encoding='utf-8'), self.local)

    def test_cancelled_apply_reapplies_without_downloading(self):
        self.cancel_on_apply = True
        self.assertEqual(self.run_update(), selfupdate.OK)
        self.assertEqual((self.root / 'manifiesto.json').read_text(encoding='utf-8'), self.local)
        journal = json.loads((self.staging / selfupdate.JOURNAL).read_text(encoding='utf-8'))
        self.assertEqual(journal['fase'], 'aplicando')
        for name in self.payloads:
            self.assertTrue((self.staging / name).is_file())

        self.cancel_on_apply = False
        self.requests.clear()
        self.assertEqual(self.run_update(), selfupdate.RESTART)
        self.assertEqual(self.requests, [])   # verified zips recovered, nothing downloaded again
        self.assertEqual((self.root / 'llvm' / 'clang.txt').read_bytes(), b'new clang')
        self.assertEqual((self.root / 'manifiesto.json').read_text(encoding='utf-8'), self.local)

    def test_corrupt_local_manifiesto_is_repaired(self):
        (self.root / 'manifiesto.json').write_text('not json', encoding='utf-8')
        self.assertEqual(self.run_update(), selfupdate.RESTART)
        self.assertEqual((self.staging / 'manifiesto-nuevo.json').read_text(encoding='utf-8'),
                         self.remoto)


if __name__ == '__main__':
    unittest.main()
