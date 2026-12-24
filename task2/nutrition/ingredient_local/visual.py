"""Frozen visual encoder, with a higher resolution path for ingredient localization."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from ingredient_plus.extract import rows, encode
from ingredient_plus.model import load
from predict import CLIP_TF, DEVICE

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HIGH = transforms.Compose([transforms.Resize((384,384)), *CLIP_TF.transforms[1:]])


@torch.inference_mode()
def patches(images, state):
    x = torch.stack([HIGH(im) for im in images]).to(DEVICE)
    out = state['model'].clip(pixel_values=x, output_hidden_states=True, interpolate_pos_encoding=True)
    return out.hidden_states[10][:,1:].half().cpu().numpy(), out.pooler_output.cpu().numpy()


def extract(split, state):
    records = rows(split)
    blocks = []
    for i in range(0,len(records),16):
        images = []
        for row in records[i:i+16]:
            with Image.open(ROOT/row['image']) as im:
                images.append(im.convert('RGB'))
        local, pooled = patches(images,state)
        blocks.append(dict(local=local,pooled=pooled,**encode(images,state)))
        if i%512==0:
            print(split,i,len(records),flush=True)
    data = {k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    np.savez(HERE/f'{split}.npz',ids=[r['dish_id'] for r in records],**data)
    print('cached',split,len(records),flush=True)


if __name__=='__main__':
    state,_,_ = load()
    for split in ('val','train'):
        extract(split,state)
