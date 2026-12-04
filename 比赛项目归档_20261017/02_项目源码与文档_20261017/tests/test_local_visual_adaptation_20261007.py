import numpy as np
from PIL import Image,ImageOps
from scripts.local_visual_adaptation_20261006.data import views,roi,preprocess,task_members,train_rois

def test_all_frame_retained_and_boundaries():
    for w,h in [(1000,300),(300,1000),(1,1),(17,13)]:
        vv=views(w,h);assert len(vv)==21 and vv[0]==(0,0,w,h)
        assert all(0<=x<a<=w and 0<=y<b<=h for x,y,a,b in vv)
        image=Image.new('L',(w,h),0).convert('RGB');image.putpixel((0,0),(255,0,0));image.putpixel((w-1,h-1),(0,0,255))
        x=preprocess(image,vv[0]);assert x.shape==(3,384,384) and np.isfinite(x).all()
    assert roi([0,0,10,10],20,20)==(0,0,13,13)
def test_exif_transposition_and_gray():
    im=Image.new('RGB',(100,50));ex=im.getexif();ex[274]=6;im.info['exif']=ex.tobytes()
    rotated=ImageOps.exif_transpose(im);assert rotated.size==(50,100)
    assert preprocess(Image.new('L',(5,8)).convert('RGB'),(0,0,5,8)).shape==(3,384,384)
def test_roi_never_crosses_train_members():
    rr=[{'file_name':str(i),'fold':i,'label':1,'rois':[i]} for i in range(5)]
    mm=task_members(rr,[1,4]);assert mm==['0','2','3'];assert set(train_rois(rr,mm))==set(mm)
