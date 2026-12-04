"""Explicit, three-part upload kit: code, official data, visual-only weights."""
import argparse,hashlib,json,tarfile,shutil
from pathlib import Path
from .data import sha,write

ROOT=Path(__file__).resolve().parents[2]
WEIGHTS=Path('F:/AI/fire_project/models/siglip2-base-patch16-384_f775b65a_20261002')
OUT=Path('F:/AI/fire_project/dist/local_visual_adaptation_20261007')
def build():
    if OUT.exists():raise FileExistsError('Preserve existing package')
    OUT.mkdir(parents=True);derived=OUT/'vision_weights';derived.mkdir()
    from safetensors import safe_open
    from safetensors.torch import save_file
    tensors={}
    with safe_open(str(WEIGHTS/'model.safetensors'),framework='pt',device='cpu') as f:
        for key in f.keys():
            if key.startswith('vision_model.'):tensors[key]=f.get_tensor(key)
    assert tensors and all(k.startswith('vision_model.') for k in tensors)
    save_file(tensors,str(derived/'model.safetensors'));shutil.copyfile(WEIGHTS/'config.json',derived/'config.json')
    with safe_open(str(derived/'model.safetensors'),framework='pt',device='cpu') as f:
        for key,value in tensors.items():
            if not __import__('torch').equal(value,f.get_tensor(key)):raise ValueError('Derived parameter differs')
    write(derived/'derivation_manifest.json',{'original_model_sha256':sha(WEIGHTS/'model.safetensors'),'revision':'f775b65a79762255128c981547af89addcfe0f88','kept_keys':sorted(tensors),'derived_sha256':sha(derived/'model.safetensors'),'policy':'All and only vision_model.* values byte-exact; text weights excluded; original checkpoint preserved'})
    label=ROOT/'train/train_image.json';names=sorted(json.loads(label.read_text(encoding='utf-8')))
    code_files=list((ROOT/'scripts/local_visual_adaptation_20261006').glob('*.py'))+list((ROOT/'configs/local_visual_adaptation_20261006').glob('*'))+[ROOT/'scripts/s16_prior_correction_20261006/__init__.py',ROOT/'scripts/s16_prior_correction_20261006/dependencies.py',ROOT/'scripts/s16_prior_correction_20261006/acceptance.py',ROOT/'scripts/s16_prior_correction_20261006/experiment.py']
    # Threshold functions currently reside in the separately sealed CPU module;
    # packages include its modules but never dispatch its local fixed-path experiment.
    code_files+=list((ROOT/'docs/coordination').glob('官方框监督局部视觉微调协议*.md'))
    code_files+=list((ROOT/'tests').glob('test_local_visual_adaptation_20261007.py'))
    parts={'code':[(p,p.relative_to(ROOT).as_posix()) for p in code_files],
           'official_data':[(ROOT/'train/images'/n,'train/images/'+n) for n in names]+[(label,'train/train_image.json'),(ROOT/'train/train_coco.json','train/train_coco.json'),(ROOT/'data/n3_20260820/official1100_grouped_folds.csv','data/n3_20260820/official1100_grouped_folds.csv')],
           'vision_weights':[(p,'vision_weights/'+p.name) for p in derived.iterdir() if p.is_file()]}
    summary={}
    for kind,files in parts.items():
        archive=OUT/f'{kind}_20261007.tar';members=[]
        with tarfile.open(archive,'x') as tar:
            for p,rel in files:
                if not p.is_file() or any(s in p.parts for s in ('private','blind','lockbox','.git')):raise ValueError('Unexpected upload path')
                members.append({'path':rel,'size_bytes':p.stat().st_size,'sha256':sha(p)});tar.add(p,arcname=rel,recursive=False)
        write(OUT/f'{kind}_members_20261007.json',{'members':members});summary[kind]={'archive':archive.name,'size_bytes':archive.stat().st_size,'sha256':sha(archive),'members':len(members)}
    write(OUT/'package_manifest_20261007.json',{'parts':summary,'formal_training_started':False,'note':'Before extraction verify tar SHA, after extraction verify every member. SSH configuration excluded.'})
    print(json.dumps(summary))
if __name__=='__main__':build()
