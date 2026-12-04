"""Competition I/O failure tests; tiny synthetic images, no model or official data."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts.competition_submission_20261014 import toolkit_20261014 as t


class CompetitionIO(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.manifest = self.root/'manifest.json'
        t.write(self.manifest, {'count': 2, 'records': [{'file_name': 'a.jpg'}, {'file_name': 'b.jpg'}]})

    def tearDown(self):
        self.tmp.cleanup()

    def test_valid_exact_members(self):
        p = self.root/'submission.json'
        t.write(p, {'a.jpg': 0, 'b.jpg': 1})
        self.assertEqual(len(t.strict_validate(p, self.manifest)), 2)

    def test_wrong_types_and_members(self):
        for index, value in enumerate([True, 0., '1', None, 2, -1]):
            p = self.root/f'invalid{index}.json'
            t.write(p, {'a.jpg': value, 'b.jpg': 0})
            with self.assertRaises(ValueError): t.strict_validate(p, self.manifest)
        for index, value in enumerate([{'a.jpg': 0}, {'a.jpg': 0, 'b.jpg': 1, 'extra.jpg': 0}, [0, 1]]):
            p = self.root/f'members{index}.json'; t.write(p, value)
            with self.assertRaises(ValueError): t.strict_validate(p, self.manifest)

    def test_duplicate_and_nonfinite_json(self):
        for index, raw in enumerate(['{"a.jpg":0,"a.jpg":1,"b.jpg":0}', '{"a.jpg":NaN,"b.jpg":0}']):
            p = self.root/f'raw{index}.json'; p.write_text(raw, encoding='utf8')
            with self.assertRaises(ValueError): t.strict_validate(p, self.manifest)

    def test_unsafe_zip_members(self):
        for name in ['/images/a.jpg', '../images/a.jpg', 'images/../a.jpg', 'C:/a.jpg', 'images\\a.jpg', 'images/a.txt']:
            with self.assertRaises(ValueError): t.safe_member(zipfile.ZipInfo(name))

    def test_audit_crc_bytes_decode_and_no_overwrite(self):
        from PIL import Image
        release = self.root/'release'; images = release/'images'; images.mkdir(parents=True)
        Image.new('RGB', (12, 9), 'red').save(images/'a.jpg')
        Image.new('RGB', (8, 13), 'blue').save(images/'b.jpg')
        (release/'instructions.pdf').write_bytes(b'fixture, not a real PDF')
        with zipfile.ZipFile(release/'images.zip', 'w') as z:
            for p in images.iterdir(): z.write(p, 'images/'+p.name)
        output = self.root/'audited'
        receipt = t.audit(release, output, 2)
        self.assertTrue(receipt['pass'])
        self.assertFalse(receipt['formal_inference_started'])
        self.assertEqual(receipt['images'], 2)
        with self.assertRaises(FileExistsError): t.audit(release, output, 2)
        (images/'a.jpg').write_bytes(b'changed')
        with self.assertRaises(ValueError): t.audit(release, self.root/'failed', 2)

    def test_prepare_hash_drift_extra_file_and_absolute_paths(self):
        images = self.root/'images'; images.mkdir()
        for name in ['a.jpg', 'b.jpg']: (images/name).write_bytes(name.encode())
        p = self.root/'fullmanifest.json'
        t.write(p, {'count': 2, 'records': [{'file_name': name, 'sha256': t.sha(images/name),
                 'bytes': (images/name).stat().st_size} for name in ['a.jpg', 'b.jpg']]})
        out = self.root/'prepared'; t.prepare(p, images, out)
        self.assertTrue(all(Path(v).is_absolute() for v in t.read(out/'images_absolute_20261014.json')))
        (images/'a.jpg').write_bytes(b'wrong')
        with self.assertRaises(ValueError): t.prepare(p, images, self.root/'damaged')
        (images/'extra.jpg').write_bytes(b'new')
        with self.assertRaises(ValueError): t.prepare(p, images, self.root/'extra')

    def test_no_inference_without_reviewed_acceptance(self):
        p = self.root/'acceptance.json'; t.write(p, {'pass': True})
        with self.assertRaises(ValueError):
            t.run(self.root/'absent_pack', self.manifest, self.root/'absent_list', p, self.root/'run', 'python')
        self.assertFalse((self.root/'run').exists())

    def test_threshold_equality_and_score_consistency(self):
        p = self.root/'scores.csv'
        fields = ['file_name', 'old_visual_score', 'ext_visual_score', 'c1_score', 'threshold', 'label']
        with p.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
            for name, score in [('a.jpg', t.C1_THRESHOLD), ('b.jpg', 0.)]:
                writer.writerow(dict(zip(fields, [name, score, score, score, t.C1_THRESHOLD, int(score >= t.C1_THRESHOLD)])))
        self.assertEqual(len(t.check_prediction_rows(p, {'a.jpg': 1, 'b.jpg': 0})), 2)
        with self.assertRaises(ValueError): t.check_prediction_rows(p, {'a.jpg': 0, 'b.jpg': 0})


if __name__ == '__main__':
    unittest.main()
