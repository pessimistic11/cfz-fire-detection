from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, urlsplit, unquote
from html import unescape
from hashlib import sha256
from io import BytesIO
import json
import re
import requests
from PIL import Image

titles = ["Infrared photo of a fire.jpg","Dark room with street light shining through window (night mode off).jpg","Yellow lamps near a window (Unsplash).jpg","Streetlamp (night).jpg","Street light night.jpg","Street at night, black and white.jpg","Night, Street, Lamp... (4267111310).jpg","Lamppost at night.jpg","Working streetlamp.JPG","Streetlights.JPG","Sunlight reflection on a window in Paris.jpg","Fire burning in a fireplace.jpg","Fireplace Burning.jpg","Cabin fireplace.JPG","A Man Walking At Night London England Black And White Street Photography (182917619).jpeg"]
ua = {"User-Agent": "CFZ-image-validation/1.0 (offline evaluation; Commons attribution preserved)"}
def get(title):
    page = 'https://commons.wikimedia.org/wiki/File:' + quote(title.replace(' ', '_'))
    try:
        text = requests.get(page, headers=ua, timeout=20)
        text.raise_for_status()
        links = re.findall(r'https://upload\.wikimedia\.org[^" <>]+', text.text)
        licence = sorted(set(re.findall(r'https?://creativecommons\.org/(?:licenses/[a-z-]+|publicdomain/zero)/[0-9.]+/?', text.text)))
        for item in links:
            raw = unescape(item).split('?')[0]
            if '/thumb/' not in raw and unquote(urlsplit(raw).path.rsplit('/',1)[-1]) == title.replace(' ', '_'):
                break
        else:
            raise ValueError("original link missing")
        res = requests.get(raw, headers=ua, timeout=(15,30))
        res.raise_for_status()
        data = res.content
        with Image.open(BytesIO(data)) as im:
            im.verify()
        h = sha256(data).hexdigest()
        Path(h + Path(title).suffix.lower()).write_bytes(data)
        Path(h + '.html').write_text(text.text,encoding='utf-8')
        return {'title':title,'source_url':page,'asset_url':raw,'license_candidates':licence,'sha256':h,'file':h+Path(title).suffix.lower()}
    except Exception as e:
        return {'title':title,'error':str(e)}

with ThreadPoolExecutor(max_workers=4) as ex:
    rows = list(ex.map(get,titles))
Path('commons_sources.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for row in rows: print(row,flush=True)

