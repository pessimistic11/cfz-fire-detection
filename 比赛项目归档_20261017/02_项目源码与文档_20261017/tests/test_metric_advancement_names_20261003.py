from pathlib import Path
import numpy as np
import pytest
from PIL import Image, ImageOps
from scripts.metric_advancement_20261002.detector_worker import _named_pil_sources

@pytest.mark.parametrize('orientation',[1,6,8])
def test_named_sources_keep_exif_pixels_and_identity(tmp_path,orientation):
    path=tmp_path/'official_original.jpg'
    pixels=np.arange(9*13*3,dtype=np.uint8).reshape(9,13,3)
    image=Image.fromarray(pixels)
    exif=Image.Exif();exif[274]=orientation
    image.save(path,exif=exif)
    with Image.open(path) as original:
        expected=np.array(ImageOps.exif_transpose(original))
    result=_named_pil_sources([path])[0]
    assert Path(result.filename).name==path.name
    assert np.array_equal(np.array(result),expected)
    assert result.getexif().get(274,1)==1

def test_named_sources_reject_duplicate_basename(tmp_path):
    with pytest.raises(RuntimeError,match='重复文件名'):
        _named_pil_sources([tmp_path/'a/x.jpg',tmp_path/'b/x.jpg'])
