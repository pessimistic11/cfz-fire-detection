"""Checks for archive acceptance failures; small files only."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from scripts.competition_archive_20261017.verify_folder_20261017 import MANIFEST, verify


class ArchiveVerification(unittest.TestCase):
    def exercise(self, change=None):
        with tempfile.TemporaryDirectory(prefix='fire_archive_verify_') as name:
            root = Path(name)
            source = root / 'source.txt'
            source.write_bytes(b'original')
            target = root / 'payload/data.txt'
            target.parent.mkdir()
            target.write_bytes(b'original')
            row = {'destination': 'payload/data.txt', 'bytes': 8,
                   'sha256': hashlib.sha256(b'original').hexdigest(),
                   'path': str(source), 'source_mtime_ns': source.stat().st_mtime_ns}
            rows = [row]
            if change: change(root, rows)
            manifest = root / MANIFEST
            manifest.parent.mkdir(parents=True)
            manifest.write_text(''.join(json.dumps(item)+'\n' for item in rows), encoding='utf-8')
            with contextlib.redirect_stdout(io.StringIO()):
                return verify(root, check_originals=True)

    def test_valid_independent_copy(self):
        self.assertTrue(self.exercise()['pass'])

    def test_corrupt_equal_size_rejected(self):
        result = self.exercise(lambda root, rows: (root/'payload/data.txt').write_bytes(b'corrupt!'))
        self.assertFalse(result['pass'])
        self.assertEqual(result['errors'][0]['reason'], 'sha256_mismatch')

    def test_missing_rejected(self):
        self.assertFalse(self.exercise(lambda root, rows: (root/'payload/data.txt').unlink())['pass'])

    def test_duplicate_rejected(self):
        self.assertFalse(self.exercise(lambda root, rows: rows.append(dict(rows[0])))['pass'])

    def test_traversal_rejected(self):
        self.assertFalse(self.exercise(lambda root, rows: rows[0].update(destination='../escape.txt'))['pass'])

    def test_original_hardlink_rejected(self):
        def change(root, rows):
            import os
            (root/'payload/data.txt').unlink()
            os.link(root/'source.txt', root/'payload/data.txt')
        result = self.exercise(change)
        self.assertFalse(result['pass'])
        self.assertEqual(result['errors'][0]['reason'], 'linked_to_original_forbidden')


if __name__ == '__main__':
    unittest.main()
