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
from installer import updates  # noqa: E402


def release(tag, data=b'example'):
    asset = dict(size=len(data), digest='sha256:' + hashlib.sha256(data).hexdigest())
    return dict(tag_name=tag, prerelease=False, draft=False, body='### Changes\r\n**Fixed**',
                target_commitish='f' * 40,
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

    def request(self, releases, action='check', payload=b''):
        self.fetch.side_effect = [io.BytesIO(json.dumps(releases).encode()), io.BytesIO(payload)]
        updates.run(self.folder, '0.5.3-rc3+abcd1234', 'stable', '123', action, self.result)
        return self.result.read_text(encoding='utf-8').splitlines()

    def test_channels(self):
        releases = [release('dev-2026-12-12-1618'), release('dev-2026-12-11-1848'),
                    dict(release('dev-2026-12-13-0900'), draft=True),
                    dict(release('dev-2026-12-13-1000'), assets=[]),
                    release('v0.5.3')]  # an upstream-style tag is never offered
        self.assertEqual(self.request(releases), ['available', 'dev-2026-12-12-1618', '0', 'Changes', 'Fixed'])
        own = dict(release('dev-2026-12-12-1618'), target_commitish='abcd1234' + '0' * 32)
        self.assertIsNone(updates.select([own], '0.5.3-rc3+abcd1234', 'preview'))
        self.assertEqual(self.request([own])[0], 'current')
        self.launch.assert_not_called()

    def test_windows(self):
        data = package()
        tag = 'dev-2026-12-12-1618'
        self.assertEqual(self.request([release(tag, data)], tag, data), ['ready', tag, '100'])
        setup, *args = self.launch.call_args.args[0]
        self.assertEqual(setup.read_bytes(), b'test')
        self.assertEqual(args, ['--self-update', self.folder, '--wait-pid', '123'])
        self.assertTrue(self.fetch.call_args.args[0].endswith('/dev-2026-12-12-1618/TotK-Setup-main-windows.zip'))

    def test_linux(self):
        tag = 'dev-2026-12-12-1618'
        with patch.object(updates, 'WIN', False):
            self.assertIsNone(updates.select([release(tag)], '0.5.3-rc3+abcd1234', 'stable'))

    def test_bad_download(self):
        tag = 'dev-2026-12-12-1618'
        data = package()
        for bad in (data[:-1], data + b'x', b'x' + data[1:]):
            self.assertEqual(self.request([release(tag, data)], tag, bad)[0], 'failed')
        unsafe = package('../outside.exe')
        self.assertEqual(self.request([release(tag, unsafe)], tag, unsafe)[0], 'failed')
        self.assertEqual(self.request([release('dev-2026-12-13-1618')], tag)[0], 'failed')
        self.launch.assert_not_called()

    def test_offline(self):
        self.fetch.side_effect = TimeoutError
        updates.run(self.folder, '0.5.3-rc3+abcd1234', 'stable', '123', 'check', self.result)
        self.assertEqual(self.result.read_bytes(), b'failed\n\n0\n')
        self.launch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
