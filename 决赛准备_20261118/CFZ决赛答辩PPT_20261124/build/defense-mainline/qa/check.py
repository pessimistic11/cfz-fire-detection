from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET
import json, re
a = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
deck = Path('output/CFZ监控火情识别_决赛答辩主线稿_20261125.pptx')
source = json.loads(Path('../答辩研究_1200图组合回放_20261125/result_1200.json').read_text(encoding='utf-8-sig'))
keys = ('visual','A1','light','C','A1_plus_C')
metrics = source['full']['metrics']
expected = [
    ['回放指标','21 视图初判','初判＋A1','初判＋光源','初判＋光源＋C','完整组合'],
    ['真火命中',*[str(metrics[k]['tp']) for k in keys]],
    ['误报',*[str(metrics[k]['fp']) for k in keys]],
    ['小火命中',*[f"{metrics[k]['small_hits']}/{metrics[k]['small_total']}" for k in keys]],
    ['未加权 F1',*[f"{metrics[k]['f1']:.4f}" for k in keys]],
]
def extract_text(root):
    return ' '.join(t.text for t in root.iter(a+'t') if t.text)
with ZipFile(deck) as pkg:
    slide10 = ET.fromstring(pkg.read('ppt/slides/slide10.xml'))
    rows = [[extract_text(cell) for cell in row.findall(a+'tc')] for row in slide10.findall('.//'+a+'tbl/'+a+'tr')]
    assert rows == expected, (rows, expected)
    assert '历史样本回放，明确标签计分 1,190 张。' in extract_text(slide10)
    endpoint = '00:00'
    for i in range(1,13):
        slide = ET.fromstring(pkg.read(f'ppt/slides/slide{i}.xml'))
        note = ET.fromstring(pkg.read(f'ppt/notesSlides/notesSlide{i}.xml'))
        prose = extract_text(slide)+' '+extract_text(note)
        assert '另行更新' not in prose and '仍在补跑' not in prose, i
        if i <= 11:
            timing = re.search(r'主讲 (\d\d:\d\d)–(\d\d:\d\d)',extract_text(note))
            assert timing and timing.group(1)==endpoint, (i,timing)
            endpoint = timing.group(2)
        else:
            assert '按提问调用' in extract_text(note)
    assert endpoint == '06:30'
    print('Verified 20 result cells, scoring footnote, 11 timed speaking notes, and 1 Q&A slide.')

