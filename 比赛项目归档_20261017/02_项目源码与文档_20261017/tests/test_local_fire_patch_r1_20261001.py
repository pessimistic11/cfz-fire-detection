import copy
import numpy as np
import pytest

from scripts.local_fire_patch_r1_20261001.runner import (
    fixed_protocol, geometry, supervision_indices, train_matrix, fit_local, score_images, partition,
)


def toy():
    rng=np.random.default_rng(9)
    tokens=rng.normal(size=(10,3,768)).astype(np.float32)
    rows=[]
    for i in range(10):
        label=i%2
        rows.append({'file_name':f'{i}.jpg','label':label,'fold':i//2,'source_family':f's{i//2}',
                     'valid_indices':[0,1],'train_indices':[0] if label else [0,1]})
        tokens[i,:,0]+=label*3
    return tokens,rows


def test_fixed_protocol_no_search():
    p=fixed_protocol()
    assert not p['extra_hyperparameter_search']
    assert p['head']['C']==1 and p['max_training_patches_per_image']==32
    assert p['token_count']==1369 and p['feature_dim']==768


def test_content_padding_and_border_tiny_fire():
    g=geometry(1000,192)
    assert 0 not in g['valid_indices'] and 1368 not in g['valid_indices']
    selected,_=supervision_indices(g,[[0,0,0.01,0.01]],1)
    assert len(selected)==1 and selected[0] in g['valid_indices']
    # A subpixel box at the image edge must survive even when the patch center is in padding.
    j=selected[0];ycenter=(j//37+.5)*14
    assert ycenter<g['offset'][1]


def test_negative_uniform_and_positive_bbox_only():
    g=geometry(518,518)
    negative,_=supervision_indices(g,[],0)
    assert len(negative)==32 and negative[0]==0 and negative[-1]==1368
    positive,_=supervision_indices(g,[[250,250,1,1]],1)
    assert positive and len(positive)<32
    with pytest.raises(ValueError): supervision_indices(g,[[0,0,1,1]],0)
    with pytest.raises(ValueError): supervision_indices(g,[],1)


def test_clip_derived_boxes_and_preserve_input():
    g=geometry(100,100);boxes=[[-1e-14,30,101,20]];before=copy.deepcopy(boxes)
    selected,clipped=supervision_indices(g,boxes,1)
    assert selected and clipped and boxes==before
    with pytest.raises(ValueError): supervision_indices(g,[[200,200,1,1]],1)


def test_weights_balance_images_within_training_classes():
    tokens,rows=toy();train=[0,1,2,3,4,5]
    x,y,w,members=train_matrix(tokens,rows,train)
    assert x.dtype==np.float64 and np.isclose(w.sum(),len(x))
    assert np.isclose(w[y==0].sum(),w[y==1].sum())
    mass={m['label']:[] for m in members}
    for m in members: mass[m['label']].append(m['weight_per_patch']*len(m['indices']))
    assert np.ptp(mass[0])==0 and np.ptp(mass[1])==0
    changed=copy.deepcopy(rows);changed[9]['label']=0
    xx,yy,ww,mm=train_matrix(tokens,changed,train)
    np.testing.assert_array_equal(w,ww)
    assert members==mm


def test_outer_label_and_bbox_changes_cannot_change_training_or_scores():
    tokens,rows=toy();train,val=partition(rows,4)
    original=fit_local(tokens,rows,train,fixed_protocol())
    changed=copy.deepcopy(rows)
    for i in val:
        changed[i]['label']=1-changed[i]['label'];changed[i]['train_indices']=[2]
        changed[i]['fire_boxes']=[[0,0,500,500]]
    new=fit_local(tokens,changed,train,fixed_protocol())
    assert original==new
    assert score_images(tokens,rows,val,original)==score_images(tokens,changed,val,new)
    for outer in range(5):
        for inner in range(5):
            if outer==inner: continue
            training,held=partition(rows,outer,inner)
            assert all(rows[i]['fold'] not in {outer,inner} for i in training)
            assert all(rows[i]['fold']==inner for i in held)


def test_max_score_excludes_padding_and_reload_formula_agrees():
    tokens,rows=toy();head=fit_local(tokens,rows,list(range(8)),fixed_protocol())
    a,peaks=score_images(tokens,rows,[8,9],head)
    b,_=score_images(tokens,rows,[8,9],head,reference=True)
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
    assert all(j in (0,1) for j in peaks)
    tokens[:,2,:]=1e20
    assert score_images(tokens,rows,[8,9],head)[0]==a
    tokens[8,0,1]=np.nan
    with pytest.raises(ValueError): score_images(tokens,rows,[8],head)


def test_exif_oriented_geometry_matches_official_coordinate_frame(tmp_path):
    from PIL import Image,ImageOps
    image=Image.new('RGB',(72,128));exif=Image.Exif();exif[274]=8
    path=tmp_path/'rotated.jpg';image.save(path,exif=exif)
    with Image.open(path) as im:
        oriented=ImageOps.exif_transpose(im)
        assert oriented.size==(128,72)
        g=geometry(*oriented.size)
    positive,_=supervision_indices(g,[[62.5,52.3,3.3,3.2]],1)
    assert positive and g['oriented_size']==[128,72]


def test_l2_normalization_is_fixed_finite_and_rejects_zero():
    from scripts.local_fire_patch_r1_20261001.runner import normalize_patches
    x=np.ones((2,3,768),dtype=np.float32);x[1]*=100
    y=normalize_patches(x)
    assert y.dtype==np.float32
    np.testing.assert_allclose(np.linalg.norm(y,axis=-1),1,atol=1e-6)
    np.testing.assert_array_equal(y[0],y[1])
    with pytest.raises(ValueError): normalize_patches(np.zeros_like(x))
    x[0,0,0]=np.nan
    with pytest.raises(ValueError): normalize_patches(x)
