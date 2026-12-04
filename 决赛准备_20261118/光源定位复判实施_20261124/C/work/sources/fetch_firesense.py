from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from io import RawIOBase
from pathlib import Path
import json
import zipfile
import requests
import cv2

root = Path(__file__).resolve().parent
destination = root/"firesense"
destination.mkdir(exist_ok=True)
url = "https://zenodo.org/api/records/836749/files/fire_videos.1406.zip/content"
size = 622676845
step = 2097152

@lru_cache(maxsize=36)
def get_block(i):
    folder = destination/"range"
    folder.mkdir(exist_ok=True)
    path=folder/f"{i:04d}.part"
    lo,hi=i*step,min((i+1)*step,size)-1
    if path.exists() and path.stat().st_size==hi-lo+1:
        return path.read_bytes()
    r=requests.get(url, headers={"Range":f"bytes={lo}-{hi}"},params={"cfz_range":lo},timeout=(12,24))
    r.raise_for_status()
    if r.headers.get("Content-Range") != f"bytes {lo}-{hi}/{size}" or len(r.content) != hi-lo+1:
        raise ValueError("range mismatch")
    path.write_bytes(r.content)
    return r.content

class Remote(RawIOBase):
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def __init__(self): self.pos=0
    def seek(self, offset, whence=0):
        self.pos=(0,self.pos,size)[whence]+offset
        if self.pos<0: raise ValueError("negative seek")
        return self.pos
    def read(self,n=-1):
        end=size if n<0 else min(size,self.pos+n)
        pieces=[]
        while self.pos<end:
            index,offset=divmod(self.pos,step)
            data=get_block(index)
            length=min(end-self.pos,len(data)-offset)
            pieces.append(data[offset:offset+length])
            self.pos+=length
        return b"".join(pieces)

archive=zipfile.ZipFile(Remote())
names=[name for name in archive.namelist() if name.endswith(".avi") or name.endswith(".mp4")]
subset=[n for n in names if n.startswith("pos/") or archive.getinfo(n).compress_size<21500000]

def extract(name):
    filename=Path(name).name
    output=destination/filename
    try:
        attempts=3
        for attempt in range(attempts):
            try:
                with zipfile.ZipFile(Remote()) as z:
                    data=z.read(name)
                break
            except (requests.RequestException,ValueError):
                if attempt==attempts-1: raise
        output.write_bytes(data)
        cap=cv2.VideoCapture(str(output))
        frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count<=0: raise ValueError("unreadable video")
        frames=[]
        for frac in (.22,.45,.65,.83):
            k=int((frame_count-1)*frac)
            cap.set(cv2.CAP_PROP_POS_FRAMES,k)
            ok,pixels=cap.read()
            if not ok: continue
            ok,encoded=cv2.imencode(".png",pixels)
            if not ok: continue
            target=destination/f"{output.stem}_{k:06d}.png"
            target.write_bytes(encoded.tobytes())
            frames.append(dict(frame_index=k,file=target.name,sha256=sha256(encoded.tobytes()).hexdigest()))
        cap.release()
        print(name,len(frames),flush=True)
        return dict(source_file=name,video_sha256=sha256(data).hexdigest(),frames=frames)
    except Exception as e:
        print(name,repr(e),flush=True)
        return dict(source_file=name,error=str(e))

with ThreadPoolExecutor(max_workers=8) as pool:
    results=list(pool.map(extract,subset))
(destination/"sources.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")

