from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageOps
prep=Path.cwd().parent
data=Path('F:/AI/离线火情规则研究_1200张_20261123/原图')
logs=prep/'多尺度视图复核_20261124/A_视图分数/out/A_21视图分数_20261124.jsonl'
rows={r['id']:r for l in logs.read_text(encoding='utf-8-sig').splitlines() if l for r in [json.loads(l)]}
ids=['D189','D195','D197','D236','D240','D277','D298','D319','D376','D474','D642','D726','R061','R116','R117','R170','R236','R326','R342','D424']
sheet=Image.new('RGB',(1200,850),'#233943')
draw=ImageDraw.Draw(sheet)
for n,k in enumerate(ids):
   r=rows[k]
   p=data/r['split']/(k+'.jpg')
   if not p.exists(): continue
   with Image.open(p) as source:
       image=ImageOps.exif_transpose(source)
       thumbnail=ImageOps.contain(image.crop(r['boxes'][r['argmax_index']]),(235,133))
       x,y=n%5*240,n//5*210
       sheet.paste(thumbnail,(x,y+24))
       draw.text((x+4,y+4),k,fill='#ffffff')
sheet.save('build/views-1200/case-review.jpg',quality=88)

