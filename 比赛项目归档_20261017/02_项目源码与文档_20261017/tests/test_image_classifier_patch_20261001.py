"""Check that pooling retains CLS and excludes it from the patch mean."""
import pytest

from scripts.image_classifier_patch_20261001.runner import fixed_protocol, pool_tokens


def test_protocol_only_adds_patch_information_and_same_forward_control():
    p=fixed_protocol()
    assert p['feature_dim']==1536 and p['controls']==['same_forward_cls_768']
    assert p['head']['C']==1.0 and p['head']['class_weight'] is None
    assert p['recall_floor']==.94 and p['extra_training_data'] is False
    assert p['patch_pooling']['include_padding_patches'] is True


def test_cls_is_not_included_in_patch_average():
    torch=pytest.importorskip('torch')
    tokens=torch.full((2,1370,768),2.0,dtype=torch.float32)
    tokens[:,0,:]=1000.0
    tokens[1,1:,:]=4.0
    pooled=pool_tokens(tokens)
    assert pooled.shape==(2,1536)
    assert torch.equal(pooled[:,:768],tokens[:,0,:])
    assert torch.equal(pooled[0,768:],torch.full((768,),2.0))
    assert torch.equal(pooled[1,768:],torch.full((768,),4.0))


@pytest.mark.parametrize('fault',['shape','nan','half'])
def test_corrupt_or_wrong_tokens_rejected(fault):
    torch=pytest.importorskip('torch')
    tokens=torch.zeros((1,1370,768),dtype=torch.float32)
    if fault=='shape':tokens=tokens[:,:1369,:]
    elif fault=='nan':tokens[0,1,0]=float('nan')
    else:tokens=tokens.half()
    with pytest.raises(ValueError):pool_tokens(tokens)
