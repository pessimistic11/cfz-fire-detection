import pytest
from scripts.local_visual_adaptation_20261006.evaluate import threshold,confusion,load_fit
from scripts.s16_prior_correction_20261006.acceptance import scan

def test_independent_threshold_replica():
    for s,y in [([0,.3,.3,1],[0,1,0,1]),([1,1],[0,1]),([0,0],[1,0])]:
        assert threshold(s,y)['threshold']==scan([{'s':a,'y':b} for a,b in zip(s,y)])
    with pytest.raises(ValueError):threshold([.1,.2],[0,0])
def test_all_negative_source_not_zero_f1():
    c=confusion([{'true_label':0,'pred':1},{'true_label':0,'pred':0}]);assert c['f1'] is None and c['recall'] is None and c['specificity']==.5
