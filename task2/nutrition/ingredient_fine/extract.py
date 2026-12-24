from pathlib import Path
import numpy as np
from PIL import Image
from torchvision.transforms import Normalize
from ingredient_plus.model import load,rows,ROOT
from .visual import clip_features
HERE=Path(__file__).resolve().parent
def describe(images,state):
    return clip_features(images,state['model'].clip,Normalize([.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711]))
if __name__=='__main__':
    state,_,_=load()
    for k in ['val','train']:
        records=rows(k)
        feats=[]
        for i in range(0,len(records),16):
            imgs=[Image.open(ROOT/r['image']).convert('RGB') for r in records[i:i+16]]
            feats.append(describe(imgs,state))
            if i%800==0:print(k,i,flush=True)
        np.savez(HERE/(k+'.npz'),ids=[r['dish_id'] for r in records],clip=np.concatenate(feats))
