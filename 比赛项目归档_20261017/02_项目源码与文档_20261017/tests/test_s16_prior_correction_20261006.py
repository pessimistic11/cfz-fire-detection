import math
import numpy as np
import pytest
from scripts.s16_prior_correction_20261006.experiment import select,sigmoid,prior_shift,check_hash
from scripts.s16_prior_correction_20261006.acceptance import scan
from scripts.s16_prior_correction_20261006.dependencies import detector_paths,verify,digest

def test_threshold_boundary_duplicate_and_extremes():
    for s,y in [([0,.5,.5,1],[0,1,0,1]),([.2,.2],[0,1]),([1,1],[0,1])]:
        t=select(s,y)['threshold']; assert t==scan([{'s':v,'y':l} for v,l in zip(s,y)])
    assert select([.2,.2],[0,1])['kind']=='all_positive'
    with pytest.raises(ValueError):select([.1,.2],[0,0])
    with pytest.raises(ValueError):select([float('nan'),.2],[0,1])
def test_extreme_sigmoid_and_batch():
    z=np.array([-1000,-5,0,5,1000]); assert np.isfinite(sigmoid(z)).all()
    np.testing.assert_array_equal(sigmoid(z),np.array([sigmoid([v])[0] for v in z]))
def test_prior_cannot_see_heldout():
    h={'train_members':['a','b','c']}; l={'a':1,'b':1,'c':0,'held':0}
    p,z=prior_shift(h,l); l['held']=1; assert prior_shift(h,l)==(p,z); assert z==math.log(2)
def test_corrupt_cache_rejected(tmp_path):
    p=tmp_path/'x';p.write_bytes(b'a');h=digest(p);p.write_bytes(b'b')
    with pytest.raises(ValueError):check_hash(p,h)
    with pytest.raises(ValueError):verify(tmp_path,{'x':h})
def test_dij_and_eo_role_binding():
    a=detector_paths('YN',2,'inner'); b=detector_paths('YN',2,'outer')
    assert len(a)==64 and len(b)==16
    assert any('YN_D12_seed20260721/train/weights/last.pt' in p for p in a)
    assert all('/YN_E2_' not in p for p in a);assert all('/YN_D' not in p for p in b)
    with pytest.raises(ValueError):detector_paths('YN',2,'inner',2)
