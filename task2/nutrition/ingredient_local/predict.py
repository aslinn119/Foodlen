"""One RGB photograph per record. No label access during inference."""
import json
import sys
import numpy as np
import torch
from PIL import Image
from itertools import islice
from ingredient_plus.model import choose,load,sha
from constrained_caption import reconcile_weights
from predict import TARGET_KEYS
from .visual import encode,patches,HERE,ROOT,DEVICE
from .train import Classifier,normalize,features,base_scores


class Session:
    def __init__(self):
        freeze = json.loads((HERE/'freeze.json').read_bytes())
        for name,digest in freeze['files'].items():
            if sha(ROOT/name)!=digest:
                raise ValueError('Changed inference file: '+name)
        self.state,self.head,_ = load()
        self.cfg = freeze['chosen']
        self.classifiers = []
        for mode in freeze['modes']:
            data = torch.load(HERE/f'{mode}.pt',map_location=DEVICE,weights_only=True)
            self.stats = data['stats']
            nets = []
            for weights in data['weights']:
                net = Classifier(mode).to(DEVICE)
                net.load_state_dict(weights)
                nets.append(net.eval())
            self.classifiers.append((nets,data['log_weight']))

    @torch.inference_mode()
    def batch(self,images):
        data = encode(images,self.state)
        scores = base_scores(data,self.head)
        if self.classifiers:
            data['local'],data['pooled'] = patches(images,self.state)
            local,global_features = normalize(*features(data),self.stats)
            estimates = []
            for nets,offset in self.classifiers:
                logits = torch.stack([net(local,global_features) for net in nets]).mean(0)
                estimates.append((logits-offset).sigmoid())
            new = torch.stack(estimates).mean(0).cpu().numpy()
            mix = self.cfg['mix']
            scores = (1-mix)*scores+mix*new
        selected = choose(scores,self.cfg['threshold'])
        result = []
        for mask,w,nums in zip(selected,data['weights'],data['numeric'],strict=True):
            items = [dict(name=self.state['vocab'][i],weight_g=max(float(w[i]),0.)) for i in np.flatnonzero(mask)]
            result.append(reconcile_weights(dict(items=items,**{k:round(max(float(v),0.),1) for k,v in zip(TARGET_KEYS,nums)})))
        return result

    def predict_many(self,paths,batch_size=16):
        if not isinstance(batch_size,int) or not 1<=batch_size<=32:
            raise ValueError('batch_size must be an integer from 1 to 32')
        source = iter(paths)
        while batch:=list(islice(source,batch_size)):
            images = []
            for path in batch:
                with Image.open(path) as im:
                    images.append(im.convert('RGB'))
            yield from self.batch(images)

    def predict(self,path):
        return next(self.predict_many([path]))


def predict_nutrition(image_path):
    return Session().predict(image_path)


if __name__=='__main__':
    for obj in Session().predict_many(sys.argv[1:]):
        print(json.dumps(obj,allow_nan=False,ensure_ascii=False))
