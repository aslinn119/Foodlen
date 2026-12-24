import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from predict import _load_b,CLIP_TF,DEVICE

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def rows(split):
    return [json.loads(l) for l in (ROOT/'annotations'/f'{split}.jsonl').read_text(encoding='utf8').splitlines()]

@torch.inference_mode()
def encode(images,state):
    model=state['model']
    x=torch.stack([CLIP_TF(im.convert('RGB')) for im in images]).to(DEVICE)
    z=model.clip(pixel_values=x).pooler_output
    logits=model.ingredient_head(z)
    flipped=model.clip(pixel_values=x.flip(3)).pooler_output
    return dict(z=z.cpu().numpy(), flip=flipped.cpu().numpy(),logits=logits.cpu().numpy(),
                flip_logits=model.ingredient_head(flipped).cpu().numpy(),
                weights=model.item_weight_head(z).cpu().numpy()*state['weight_norm'],
                numeric=(model.norm_head(z).cpu()*state['std']+state['mean']).numpy())

def extract(split,state):
    records=rows(split)
    batches=[]
    for i in range(0,len(records),32):
        images=[]
        for r in records[i:i+32]:
            with Image.open(ROOT/r['image']) as im:
                images.append(im.convert('RGB'))
        batches.append(encode(images,state))
    data={k:np.concatenate([b[k] for b in batches]) for k in batches[0]}
    np.savez(HERE/(split+'.npz'),**data,ids=[r['dish_id'] for r in records])
    print(split,len(records),state['threshold'],flush=True)

if __name__=='__main__':
    state=_load_b('checkpoints_lora_mt_normalized')
    for split in ('val','train'):
        extract(split,state)
