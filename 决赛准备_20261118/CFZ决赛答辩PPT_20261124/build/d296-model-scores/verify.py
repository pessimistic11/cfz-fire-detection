from pathlib import Path
from zipfile import ZipFile
from lxml import etree as E
root = Path('build/d296-model-scores')
target = next((root/'validated').glob('*.pptx'))
with ZipFile(root/'调整前.pptx') as old, ZipFile(target) as new:
    assert set(old.namelist()) == set(new.namelist())
    assert [part for part in old.namelist() if old.read(part) != new.read(part)] == ['ppt/slides/slide6.xml']
    slide = E.fromstring(new.read('ppt/slides/slide6.xml'))
    p = '{http://schemas.openxmlformats.org/presentationml/2006/main}'
    a = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
    shapes = {sp.find('.//'+p+'cNvPr').get('name'): ''.join(t.text for t in sp.iter(a+'t') if t.text)
              for sp in slide.iter(p+'sp')}
    assert shapes['整图内模型得分数值'] == '0.004'
    assert shapes['放大图内模型得分数值'] == '0.999'
    assert shapes['21 视图策略'] == '21 视图取最高分'
    assert shapes['放大图内模型得分说明'] == '该窗口得分'
    assert '单视图得分' not in shapes and '21 视图得分' not in shapes
print('Both scores are embedded as editable text on the images; all other slides and assets are preserved.')
