from pathlib import Path
from PIL import Image,ImageOps
import numpy as np
import hashlib,json,runpy
project=Path.cwd()
prep=project.parent
work=project/'build/visual-validation'
rule=runpy.run_path(str(prep/'三路免训练实验_20261124/A_高光压缩/scripts/a20_highlight_rule_20261124.py'))
gray=rule['gray_u8']
tonemap=rule['tonemap']
report=json.loads((prep/'答辩算法证据_20261125/A_同平均亮度对照_20261125.json').read_text(encoding='utf-8-sig'))
d=next(q for q in report['cases'] if q['id']=='D424')
source=Path(d['image_path'])
assert hashlib.sha256(source.read_bytes()).hexdigest()==d['sha256']
with Image.open(source) as im:
    raw=ImageOps.exif_transpose(im).convert('RGB')
compressed,_=tonemap(raw)
control=Image.fromarray(np.rint(np.asarray(raw,dtype=np.uint8)*np.float32(d['control_alpha'])).astype(np.uint8))
for key,variant,image,luminance in [
    ('raw','原图',raw,'raw_mean_luma'),
    ('equal_mean_control','整图变暗',control,'control_mean_luma'),
    ('a1_transform','仅压高光',compressed,'a1_mean_luma')]:
    pixels=np.asarray(image,dtype=np.uint8)
    assert hashlib.sha256(pixels.tobytes()).hexdigest()==d[key]['pixel_key'],key
    assert abs(float(gray(pixels).mean())-d[luminance])<1e-9,key
    image.save(work/f'D424_{variant}.png')
    print(key,d[key]['score'],d[luminance])

