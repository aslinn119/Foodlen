"""Extract Task2 B and zero-shot ingredient evidence from images alone."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from entities import ALIASES, EXCLUDED
from multi_objective import read, RESULTS


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task2', type=Path)
    parser.add_argument('clip_dir', type=Path)
    parser.add_argument('data', type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.task2.resolve()))
    from predict import _load_b, CLIP_TF, DEVICE
    torch.set_num_threads(4)
    checkpoint = args.task2/'checkpoints_lora_mt_normalized'/'best_model.pt'
    with checkpoint.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if not digest.startswith('2137f327e97f'):
        raise ValueError('Expected normalized Task2 B')
    session = _load_b('checkpoints_lora_mt_normalized')
    clip = CLIPModel.from_pretrained(args.clip_dir, local_files_only=True).eval().to(DEVICE)
    processor = CLIPProcessor.from_pretrained(args.clip_dir, local_files_only=True)
    names = sorted(set(ALIASES) - EXCLUDED)
    prompts = ['a food photo showing ' + name.replace('_', ' ') for name in names]
    tokens = processor(text=prompts, padding=True, return_tensors='pt').to(DEVICE)
    embeddings = torch.nn.functional.normalize(clip.get_text_features(**tokens), dim=1)
    pools = read(RESULTS/'extension.jsonl') + read(RESULTS/'pool_study.jsonl')
    outputs = {}
    for start in range(0, len(pools), 16):
        images = []
        batch = pools[start:start+16]
        for row in batch:
            with Image.open(args.data/row['image_id']) as image:
                images.append(image.convert('RGB'))
        pixels = torch.stack([CLIP_TF(im) for im in images]).to(DEVICE)
        probs = session['model'](pixels)['ingredient'].sigmoid().cpu().tolist()
        inputs = processor(images=images, return_tensors='pt').to(DEVICE)
        visual = torch.nn.functional.normalize(clip.get_image_features(**inputs), dim=1)
        sims = (visual @ embeddings.T).cpu().tolist()
        for row, p, s in zip(batch, probs, sims, strict=True):
            outputs[row['image_id']] = dict(task2=p, clip=s)
    print(len(outputs), len(session['vocab']), len(names), DEVICE)
    result = dict(checkpoint=digest, task2=session['vocab'], clip=names, images=outputs)
    (RESULTS/'ingredient_evidence.json').write_text(json.dumps(result), encoding='utf8')


if __name__ == '__main__':
    main()
