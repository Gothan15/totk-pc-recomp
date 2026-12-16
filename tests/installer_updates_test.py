"""Offline tests of the Setup download and handoff. Run with python tests/installer_updates_test.py."""
import hashlib
import io
import json
import os
import sys
import tempfile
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
        # A rerun2 build (own release listed) sees only newer rerun2 prereleases: never the
        # newer rerun/dev/main releases, in either menu channel. (rerun2 was missing from
        # updates.BRANCHES/parse, so its own releases were invisible and canal='rerun2'
        # from the kit manifiesto fell through to the menu channel.)
        own2 = release('rerun2-2026-12-15-1700', commit='abcd1234' + '0' * 32)
        releases = [release('main-2026-12-15-1900'), release('rerun-2026-12-15-1830'),
                    release('dev-2026-12-15-1820'), release('rerun2-2026-12-15-1800'),
                    dict(release('rerun2-2026-12-15-1850'), draft=True), own2]
        for channel in ('stable', 'preview'):
            self.assertEqual(self.request(releases, channel=channel)[1],
                             'rerun2-2026-12-15-1800')
        # Nothing newer on rerun2: current, even with newer rerun/dev/main listed.
        self.assertEqual(self.request(releases[:3] + [own2])[0], 'current')
        # Own rerun2 release not listed but the kit manifiesto names rerun2: that branch
        # only, even in stable; and preview with no own release includes rerun2.
        self.assertEqual(
            updates.select(releases, '0.5.3-rc3+abcd1234', 'stable', canal='rerun2')[0],
            'rerun2-2026-12-15-1800')
        self.assertEqual(
            updates.select([release('main-2026-12-15-1900'),
                            release('rerun2-2026-12-15-1800')],
                           '0.5.3-rc3+ffff0000', 'preview')[0],
            'rerun2-2026-12-15-1800')
        self.assertEqual(updates.parse('rerun2-2026-12-15-1800'),
                         ('rerun2', (2026, 12, 15, 1800)))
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
        self.assertEqual(selfupdate._elegir_release(
            releases + [rel('rerun2-2026-12-13-1400')], 'rerun2')['tag_name'],
            'rerun2-2026-12-13-1400')
        self.assertEqual(selfupdate._canal('{"canal": "rerun2"}'), 'rerun2')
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


if __name__ == '__main__':
    unittest.main()
