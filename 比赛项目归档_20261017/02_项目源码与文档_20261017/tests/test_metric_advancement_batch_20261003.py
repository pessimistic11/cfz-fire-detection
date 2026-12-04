from pathlib import Path
from types import SimpleNamespace
import pytest
from PIL import Image
from scripts.metric_advancement_20261002.detector_worker import _predict_named_batches

class EntireListLoader:
    def __init__(self,reverse=False):self.calls=[];self.reverse=reverse
    def predict(self,source,**kwargs):
        self.calls.append([Path(im.filename).name for im in source])
        images=source[::-1] if self.reverse else source
        return iter(SimpleNamespace(path=im.filename) for im in images)

def files(tmp_path):
    paths=[tmp_path/f'original_{i}.png' for i in range(5)]
    for p in paths:Image.new('RGB',(5,7)).save(p)
    return paths

def test_explicit_batches_limit_even_loader_ignores_batch(tmp_path):
    paths=files(tmp_path);model=EntireListLoader()
    results=list(_predict_named_batches(model,paths,batch=2))
    assert [len(x) for x in model.calls]==[2,2,1]
    assert [Path(r.path).name for r in results]==[p.name for p in paths]

def test_prediction_order_mismatch_is_rejected(tmp_path):
    with pytest.raises(RuntimeError,match='顺序/文件名'):
        list(_predict_named_batches(EntireListLoader(reverse=True),files(tmp_path),batch=2))

def test_duplicate_names_across_batches_are_rejected(tmp_path):
    paths=files(tmp_path)
    with pytest.raises(RuntimeError,match='重复文件名'):
        list(_predict_named_batches(EntireListLoader(),paths+[paths[0]],batch=2))
