"""Frozen Task2 B inference for one photograph or a batch."""
import sys
from .train import Spatial,HERE,ROOT,DEVICE,torch,json,np,sha,normalize,features,base_scores,choose
from ingredient_local.predict import Session as Previous,patches,encode,reconcile_weights,TARGET_KEYS


class Session(Previous):
    def __init__(self):
        super().__init__()
        freeze=json.loads((HERE/'matched.json').read_bytes())
        for f,digest in freeze['hashes'].items():
            if sha(ROOT/f)!=digest:
                raise ValueError(f)
        self.new=freeze['config']
        self.tail=np.array(freeze['tail'])
        self.spatial=[]
        for mode in freeze['modes']:
            saved=torch.load(HERE/f'{mode}.pt',map_location=DEVICE,weights_only=True)
            nets=[]
            for state in saved['weights']:
                model=Spatial(mode).to(DEVICE)
                model.load_state_dict(state)
                nets.append(model.eval())
            self.spatial.append((nets,saved['offset']))

    @torch.inference_mode()
    def batch(self,images):
        data=encode(images,self.state)
        data['local'],data['pooled']=patches(images,self.state)
        x,z=normalize(*features(data),self.stats)
        def mean_score(heads):
            return torch.stack([(torch.stack([net(x,z) for net in nets]).mean(0)-offset).sigmoid()
                                for nets,offset in heads]).mean(0).cpu().numpy()
        old=.75*base_scores(data,self.head)+.25*mean_score(self.classifiers)
        mix=self.new['mix']
        score=(1-mix)*old+mix*mean_score(self.spatial) if mix else old
        selected=choose(score+self.new['discount']*self.tail,self.new['threshold'])
        out=[]
        for mask,w,nums in zip(selected,data['weights'],data['numeric'],strict=True):
            items=[dict(name=self.state['vocab'][i],weight_g=max(float(w[i]),0.)) for i in np.flatnonzero(mask)]
            out.append(reconcile_weights(dict(items=items,**{k:round(max(float(v),0.),1) for k,v in zip(TARGET_KEYS,nums)})))
        return out


def predict_nutrition(path):
    return Session().predict(path)


if __name__=='__main__':
    for obj in Session().predict_many(sys.argv[1:]):
        print(json.dumps(obj,allow_nan=False,ensure_ascii=False))
