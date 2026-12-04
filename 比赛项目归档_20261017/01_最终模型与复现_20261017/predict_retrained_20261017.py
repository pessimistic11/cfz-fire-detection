"""Run final fixed decision rule with a reviewer's completed reproduction checkpoint.

This never alters the delivered winning checkpoint or claims the old official score.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / 'model/V_official/code'))
    sys.path.insert(0, str(root / 'code'))
    os.environ.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONDONTWRITEBYTECODE': '1'})
    from predict_final_20261017 import paths_for, postprocess, sha, write, read
    from scripts.local_visual_adaptation_rev2_20261007.model import HybridClassifier
    from scripts.f1_candidate_delivery_20261007.predict import load_image, views_for, score_visual
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-run', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run = args.training_run.resolve()
    receipt_path = run / 'training_reproduction_receipt_20261017.json'
    receipt = read(receipt_path)
    if receipt.get('pass') is not True or receipt.get('mode') != 'FULL_OFFICIAL1100_20EPOCH_REPRODUCTION' or receipt.get('optimizer_steps') != 2760:
        raise ValueError('Requires a complete verified 1100-image/20-epoch reproduction; engineering-only fits are refused')
    checkpoint = run / 'last.pt'
    if receipt['checkpoint_sha256'] != sha(checkpoint):
        raise ValueError('Reproduction checkpoint changed')
    images = paths_for(args.images)
    out = args.out.resolve()
    if out == root or root in out.parents:
        raise ValueError('Outputs must stay outside the immutable package')
    out.mkdir(parents=True, exist_ok=False)
    try:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError('CUDA BF16 required')
        model = HybridClassifier(str(root / 'model/V_official/vision_weights'), 'adapted', None)
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'), strict=True)
        model.eval().cuda()
        score_path = out / 'retrained_scores_20261017.csv'
        with score_path.open('x', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['file_name', 'visual_score'], lineterminator='\n')
            writer.writeheader()
            for name, path in images.items():
                image = load_image(path)
                score = score_visual(model, image, views_for(image))['score']
                writer.writerow({'file_name': name, 'visual_score': repr(score)})
                handle.flush()
        result = postprocess(score_path, 'visual_score', images, out)
        result.update({'pass': True, 'mode': 'RETRAINED_MODEL_FIXED_FINAL_RULE',
                       'checkpoint_sha256': sha(checkpoint), 'training_receipt_sha256': sha(receipt_path),
                       'official_f1_unknown_for_this_retrained_model': True,
                       'delivered_winning_weights_unchanged': True})
        write(out / 'retrained_predict_receipt_20261017.json', result)
        print(json.dumps(result), flush=True)
    except BaseException as exc:
        write(out / 'failure_20261017.json', {'pass': False, 'type': type(exc).__name__, 'error': str(exc)})
        raise


if __name__ == '__main__':
    main()
