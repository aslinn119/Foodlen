"""Fine detail kernel classifier for rare and common ingredients."""
import sys,json
import numpy as np
import torch
from .extract import HERE,ROOT,rows,describe
from ingredient_spatial.matched_predict import Session as Parent
from ingredient_spatial.train import sha,choose,base_scores,features,normalize,infer,VOCAB
from ingredient_local.predict import encode,patches,reconcile_weights,TARGET_KEYS

PRIOR=ROOT/'ingredient_spatial'

def normalize_clip(x,center):
    v=x-center
    return v/np.maximum(1e-8,np.linalg.norm(v,axis=2,keepdims=True))

def similarity(x,y):
    return np.stack([x[:,j]@y[:,j].T for j in range(x.shape[1])])

def kernel(s,kind,gamma):
    avg=s[[1,4,7]].mean(0)
    details=s[[2,3,5,6,8,9]].mean(0)
    score=[s[0],.4*s[0]+.3*avg+.3*details,.15*s[0]+.35*avg+.5*details][kind]
    return np.exp(gamma*(score.astype(float)-1))

def old_scores(session,data):
    x,z=normalize(*features(data),session.stats)
    def prob(heads):
        return torch.stack([(torch.stack([infer(net,x,z) for net in nets]).mean(0)-offset).sigmoid() for nets,offset in heads]).mean(0).cpu().numpy()
    score=.75*base_scores(data,session.head)+.25*prob(session.classifiers)
    m=session.new['mix']
    return (1-m)*score+m*prob(session.spatial)

def fit():
    if (HERE/'freeze.json').exists():raise RuntimeError('Frozen')
    session=Parent()
    def split(name):
        cache=np.load(HERE/(name+'.npz'))
        records=rows(name)
        assert cache['ids'].tolist()==[r['dish_id'] for r in records]
        sets=[{it['name'] for it in r['target']['items']} for r in records]
        return cache['clip'],np.array([[v in s for v in VOCAB] for s in sets]),sum(map(len,sets))
    x,y,_=split('train')
    z,truth,total=split('val')
    data=dict(np.load(PRIOR/'val.npz'))
    assert data['ids'].tolist()==np.load(HERE/'val.npz')['ids'].tolist()
    old=old_scores(session,data)
    tail=session.tail.astype(bool)
    def metric(mask):
        tp=int((mask&truth).sum()); fp=int(mask.sum())-tp
        hit=int((mask&truth&tail).sum()); extra=int(mask[:,tail].sum())-hit
        return dict(micro=2*tp/(tp+fp+total),precision=tp/(tp+fp),tp=tp,fp=fp,recall=tp/total,
                    tail_hits=hit,tail_fp=extra,tail_f=2*hit/(hit+extra+int(truth[:,tail].sum())))
    base=metric(choose(old+session.new['discount']*tail,session.new['threshold']))
    assert abs(base['micro']-session.new['micro'])<1e-9
    center=x.mean(0)
    basis=normalize_clip(x,center)
    train=similarity(basis,basis)
    validation=similarity(normalize_clip(z,center),basis)
    prior=y.mean(0)
    pool=[];heads=[]
    for kind in range(3):
        for gamma,reg in [(.5,.12),(1.5,.05)]:
            k=kernel(train,kind,gamma)
            k.flat[::len(x)+1]+=reg
            coef=np.linalg.solve(k,y-prior)
            pred=kernel(validation,kind,gamma)@coef+prior
            heads.append((kind,gamma,coef))
            for mix in [.15,.3,.45,.6]:
                for bonus in [0,.025,.05]:
                    score=(1-mix)*old+mix*pred+bonus*tail
                    idx=np.argsort(-score,axis=1,kind='stable')[:,:16]
                    hits=np.take_along_axis(truth,idx,axis=1)
                    rest=np.take_along_axis(score,idx,axis=1)[:,1:][hits[:,1:]]
                    need=base['tp']-int(hits[:,0].sum())
                    if need>len(rest):continue
                    threshold=float(np.sort(rest)[-need])-1e-6
                    m=metric(choose(score,threshold))
                    pool.append(dict(head=len(heads)-1,mix=mix,bonus=bonus,threshold=threshold,**m))
    valid=[r for r in pool if r['tp']>=base['tp'] and r['fp']<=base['fp'] and r['tail_hits']>=base['tail_hits'] and r['tail_fp']<=base['tail_fp']]
    print('previous',base,'eligible',len(valid),'best micro',max(pool,key=lambda m:m['micro']),flush=True)
    (HERE/'search.json').write_text(json.dumps(pool,indent=2))
    if not valid:return
    best=max(valid,key=lambda m:m['micro']+.12*m['tail_f'])
    print('selected',best,flush=True)
    kind,gamma,coef=heads[best['head']]
    np.savez_compressed(HERE/'head.npz',basis=basis,center=center,coef=coef,prior=prior,kind=kind,gamma=gamma)
    deps=[HERE/k for k in ['visual.py','extract.py','model.py','head.npz','protocol.json']]+[PRIOR/'matched.json']
    with (HERE/'freeze.json').open('x') as f:
        json.dump(dict(previous=base,selected=best,eligible=len(valid),hashes={p.relative_to(ROOT).as_posix():sha(p) for p in deps}),f,indent=2)

class Session(Parent):
    def __init__(self):
        super().__init__()
        meta=json.loads((HERE/'freeze.json').read_bytes())
        for k,h in meta['hashes'].items():
            if sha(ROOT/k)!=h:raise ValueError(k)
        self.cfg_fine=meta['selected']
        self.fine=dict(np.load(HERE/'head.npz'))

    @torch.inference_mode()
    def batch(self,images):
        data=encode(images,self.state)
        data['local'],data['pooled']=patches(images,self.state)
        old=old_scores(self,data)
        h=self.fine;cfg=self.cfg_fine
        shared=similarity(normalize_clip(describe(images,self.state),h['center']),h['basis'])
        pred=kernel(shared,int(h['kind']),float(h['gamma']))@h['coef']+h['prior']
        score=(1-cfg['mix'])*old+cfg['mix']*pred+cfg['bonus']*self.tail
        mask=choose(score,cfg['threshold'])
        result=[]
        for keep,w,nums in zip(mask,data['weights'],data['numeric'],strict=True):
            items=[dict(name=VOCAB[i],weight_g=max(0.,float(w[i]))) for i in np.flatnonzero(keep)]
            result.append(reconcile_weights(dict(items=items,**{k:round(max(float(v),0.),1) for k,v in zip(TARGET_KEYS,nums)})))
        return result

def predict_nutrition(path):
    return Session().predict(path)

if __name__=='__main__':
    if sys.argv[1:]==['--train']:fit()
    else:
        for obj in Session().predict_many(sys.argv[1:]):print(json.dumps(obj,allow_nan=False))
