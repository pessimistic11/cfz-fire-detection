import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('safe_veto_test_module',Path(__file__).with_name('export_safe_20261017.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

@pytest.mark.parametrize('old,new,red,expected',[
    (.9,.9,0,True),(.9,.9+5e-7,0,True),(.9,.9,1,False),
    (.9,.9+2e-6,0,False),(.9,.6645,0,False),(.55,.55-1e-8,0,False),
    (.54,.54,0,False),(.9958,.9959,0,False)])
def test_only_reliable_zero_red_can_veto(old,new,red,expected):
    assert m.may_veto_roi(old,new,red) is expected

@pytest.mark.parametrize('old,new,red',[(float('nan'),.9,0),(.9,float('inf'),0),(.9,.9,-1),(.9,.9,False)])
def test_invalid_evidence_is_rejected(old,new,red):
    with pytest.raises(ValueError):m.may_veto_roi(old,new,red)
