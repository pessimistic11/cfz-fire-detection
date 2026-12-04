import copy
import numpy as np
import pytest
from scipy.special import expit

from scripts.hard_negative_patch_20261001.runner import (
    fixed_protocol,logits,select_negative,mine,validate_seed,
)
from scripts.local_fire_patch_r1_20261001.runner import fit_local,train_matrix,partition


def toy():
    tokens=np.random.default_rng(11).normal(size=(10,40,768)).astype(np.float32)
    rows=[]
    for i in range(10):
        label=i%2
        rows.append({'file_name':f'{i}.jpg','label':label,'fold':i//2,'source_family':f's{i//2}',
                     'valid_indices':list(range(40)),
                     'train_indices':list(np.linspace(0,39,32,dtype=int).astype(int)) if label==0 else [0,1,2]})
    train,_=partition(rows,4)
    head=fit_local(tokens,rows,train,fixed_protocol())
    return tokens,rows,train,{'train_names':[rows[i]['file_name'] for i in train],'head':head}


def test_one_fixed_change_and_one_pass():
    p=fixed_protocol()
    assert p['mining_passes']==1 and p['negative_uniform_count']==p['negative_hard_count']==16
    assert not p['calibration_change'] and not p['aggregation_change']
    assert not p['extra_hyperparameter_search'] and not p['gpu_forward_required']
    assert p['head']['C']==1 and p['max_training_patches_per_image']==32


def test_unsquashed_logits_preserve_order_after_sigmoid_saturates():
    head={'mean':[0.],'scale':[1.],'coef':[1.],'intercept':0.}
    values=np.arange(1000,1040,dtype=float).reshape(-1,1)
    rank=logits(values,head)
    assert np.all(expit(rank)==1)
    selected,uniform,hard=select_negative(list(range(40)),rank)
    assert hard[0]==max(set(range(40))-set(uniform))
    assert len(selected)==32 and not set(uniform)&set(hard)


def test_ties_choose_low_patch_index_and_small_sets_have_no_duplicates():
    selected,uniform,hard=select_negative(list(range(40)),np.zeros(40))
    assert hard==sorted(set(range(40))-set(uniform))[:16]
    selected,uniform,hard=select_negative([3,5,8],np.ones(3))
    assert selected==[3,5,8] and not hard


def test_nonfinite_or_duplicate_candidates_are_rejected():
    with pytest.raises(ValueError):select_negative([0,1],[0,np.nan])
    with pytest.raises(ValueError):select_negative([0,0],[0,1])
    with pytest.raises(ValueError):logits(np.array([[np.nan]]),{'mean':[0.],'scale':[1.],'coef':[1.],'intercept':0.})


def test_seed_must_match_exact_training_members_and_supervision():
    tokens,rows,train,seed=toy();validate_seed(rows,train,seed)
    bad=copy.deepcopy(seed);bad['train_names'].append('held.jpg')
    with pytest.raises(ValueError):validate_seed(rows,train,bad)
    bad=copy.deepcopy(seed);bad['head']['training_patch_members'][0]['indices']=[99]
    with pytest.raises(ValueError):validate_seed(rows,train,bad)


def test_training_only_selection_preserves_positives_and_originals():
    tokens,rows,train,seed=toy();before=copy.deepcopy(rows)
    changed,audit=mine(tokens,rows,train,seed,fixed_protocol())
    assert rows==before
    assert {r['file_name'] for r in audit}=={rows[i]['file_name'] for i in train if rows[i]['label']==0}
    for i,row in enumerate(rows):
        if i not in train or row['label']==1:assert changed[i]==row
        else:assert len(changed[i]['train_indices'])==len(row['train_indices'])==32


def test_held_labels_boxes_and_features_cannot_change_mining_or_model():
    tokens,rows,train,seed=toy();p=fixed_protocol();a,aa=mine(tokens,rows,train,seed,p)
    changed=copy.deepcopy(rows);other=tokens.copy()
    for i in [8,9]:
        changed[i]['label']=1-changed[i]['label'];changed[i]['train_indices']=[39];changed[i]['fire_boxes']=[[0,0,500,500]]
        other[i]=np.nan
    b,bb=mine(other,changed,train,seed,p)
    assert aa==bb
    assert fit_local(tokens,a,train,p)==fit_local(other,b,train,p)


def test_count_and_class_weights_unchanged_and_reference_formula_agrees():
    tokens,rows,train,seed=toy();p=fixed_protocol()
    changed,a=mine(tokens,rows,train,seed,p);reference,b=mine(tokens,rows,train,seed,p,reference=True)
    assert [r['selected_indices'] for r in a]==[r['selected_indices'] for r in b]
    x,y,w,old=train_matrix(tokens,rows,train);xx,yy,ww,new=train_matrix(tokens,changed,train)
    assert x.shape==xx.shape
    np.testing.assert_array_equal(y,yy);np.testing.assert_array_equal(w,ww)
    assert [r['weight_per_patch'] for r in old]==[r['weight_per_patch'] for r in new]


def test_both_outer_and_inner_sources_are_excluded():
    _,rows,_,_=toy()
    for outer in range(5):
        for inner in range(5):
            if outer==inner:continue
            train,val=partition(rows,outer,inner)
            assert all(rows[i]['fold'] not in {outer,inner} for i in train)
            assert all(rows[i]['fold']==inner for i in val)
