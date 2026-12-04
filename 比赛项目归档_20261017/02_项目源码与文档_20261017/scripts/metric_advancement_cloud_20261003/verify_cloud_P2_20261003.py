"""Independent CPU recomputation and source isolation for freshly sealed cloud P2."""
import csv,hashlib,json,tarfile
from pathlib import Path
import numpy as np
base=Path('F:/AI/fire_project/runs/metric_advancement_cloud_20261003_0947')
archive=base/'cloud_P2_recovery_20261003.tar.gz';dest=base/'recovered_P2_20261003'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(archive)=='d89e75acf883a3b0f0b4acfd1f5c2e87adc61024601b6c167e1b4b0e329fb2e9'
dest.mkdir(exist_ok=True)
with tarfile.open(archive) as t:
    members=t.getmembers();assert all(m.isfile() and not m.name.startswith('/') and '..' not in m.name.split('/') for m in members)
    assert len({m.name for m in members})==len(members)
    for m in members:
        target=dest/m.name
        assert target.resolve().is_relative_to(dest.resolve())
        data=t.extractfile(m).read()
        if target.exists():assert target.read_bytes()==data
        else:
            target.parent.mkdir(parents=True,exist_ok=True)
            with open(target,'xb') as f:f.write(data)
run=dest/'run_attempt2';sem=run/'semantic';meta=json.loads((sem/'extraction_meta.json').read_text(encoding='utf-8'))
seal='a8d681676197bf58a6acc29513ba28d124e1bda4dda89665fc3e2555965bc573'
assert meta['frozen_protocol_sha256']==seal
for n,h in meta['outputs_sha256'].items():
    suffix='.json' if n in {'view_coords_all','single_batch_gate'} else '.npy'
    assert sha(sem/(n+suffix))==h,n
names=meta['file_order'];assert len(names)==len(set(names))==1100
emb=np.load(sem/'image_embeddings.npy');text=np.load(sem/'text_embeddings.npy');cos=np.load(sem/'view_cosines.npy')
assert emb.shape==(1100,5,768) and text.shape==(8,768) and cos.shape==(1100,5,8)
assert np.isfinite(emb).all() and np.isfinite(text).all() and np.isfinite(cos).all()
manual=np.einsum('nvd,td->nvt',emb.astype(np.float64),text.astype(np.float64)).astype(np.float32)
cosdiff=float(np.max(np.abs(manual-cos)));assert np.array_equal(manual,cos)
features={'S8':cos[:,0,:].astype(np.float64),'S16':np.concatenate([cos[:,0,:],cos[:,1:5,:].max(axis=1)],axis=1).astype(np.float64)}
project=Path.cwd();rows=list(csv.DictReader(open(project/'data/n3_20260820/official1100_grouped_folds.csv',encoding='utf-8')))
fold={r['file_name']:int(r['fold']) for r in rows};idx={n:i for i,n in enumerate(names)}
assert set(names)==set(fold)
maxscore=maxparam=0.;seen=set()
for branch in ['S8','S16']:
    for path in sorted((run/'heads'/branch).glob('*.json')):
        rec=json.loads(path.read_text(encoding='utf-8'));assert rec['frozen_protocol_sha256']==seal
        outer=rec['outer'];inner=rec['inner'];sources=set(range(5))-{outer}
        if inner is not None:sources-={inner}
        assert set(rec['member_sources'])==sources
        expected_train=[n for n in names if fold[n] in sources]
        expected_score=[n for n in names if fold[n]==rec['score_fold']]
        assert rec['train_members']==expected_train and rec['score_members']==expected_score
        assert len(expected_train)==rec['n_train'] and len(expected_score)==rec['n_score']
        x=features[branch][[idx[n] for n in expected_train]];mean=x.mean(axis=0);var=x.var(axis=0);scale=np.where(var==0,1,np.sqrt(var))
        pd=max(float(np.max(np.abs(mean-rec['scaler']['mean']))),float(np.max(np.abs(scale-rec['scaler']['scale']))));maxparam=max(maxparam,pd);assert pd<=1e-12
        z=(features[branch][[idx[n] for n in expected_score]]-mean)/scale
        scores=1/(1+np.exp(-(z@np.asarray(rec['coef'][0])+rec['intercept'][0])))
        saved=np.load(path.with_name(path.stem+'_scores.npy'),allow_pickle=True)
        assert [str(x[0]) for x in saved]==expected_score
        sd=float(np.max(np.abs(scores-np.array([float(r[1]) for r in saved]))));maxscore=max(maxscore,sd);assert sd<=1e-12
        assert rec['classes']==[0,1] and 0<rec['n_iter']<5000
        seen.add(rec['fit_id'])
assert len(seen)==50
receipt={'status':'PASS','n_heads':50,'n_images':1100,'cloud_seal_sha256':seal,'cosine_max_diff':cosdiff,'scaler_max_diff':maxparam,'head_score_max_diff':maxscore,'source_isolation_pass':True,'no_F1_Recall_computed':True}
(base/'cloud_P2_independent_check_20261003.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
