from pathlib import Path
import json,hashlib
import numpy as np
from .extract import HERE,ROOT,encode,rows
from predict import _load_b,TARGET_KEYS
from constrained_caption import reconcile_weights
from metrics import ingredient_f1

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)

def features(data):
    return (data['z'].astype(float)+data['flip'])/2

def fit(train,labels):
    x=features(train)
    center=x.mean(0)
    basis=unit(x-center)
    gram=np.exp(1.5*(basis@basis.T-1))
    prior=labels.mean(0)
    coef=np.linalg.solve(gram+.1*np.eye(len(x)),labels-prior)
    return dict(center=center,basis=basis,coef=coef,prior=prior)

def scores(data,head):
    x=unit(features(data)-head['center'])
    ridge=np.exp(1.5*(x@head['basis'].T-1))@head['coef']+head['prior']
    logits=data['logits'].astype(float)
    avg=(logits+data['flip_logits'])/2
    freq=np.log(np.maximum(head['prior'],.001)/.03)
    return [1/(1+np.exp(-v)) for v in (logits,avg,avg+.5*freq,avg+freq)]+[ridge]

def choose(score,threshold):
    idx=np.argsort(-score,axis=1,kind='stable')[:,:16]
    keep=np.take_along_axis(score,idx,axis=1)>=threshold
    keep[:,0]=True
    result=np.zeros_like(score,dtype=bool)
    np.put_along_axis(result,idx,keep,axis=1)
    return result

def names(records):
    return [[item['name'] for item in r['target']['items']] for r in records]

def search(data,head,truth,vocab):
    all_scores=scores(data,head)
    labels=np.array([[name in row for name in vocab] for row in truth])
    total=sum(len(set(row)) for row in truth)
    candidates=[]
    for k in range(4):
        for mix in ([0] if k==0 else [.0,.25,.5,.75,1.]):
            if mix==1 and k!=1: continue
            score=all_scores[k]*(1-mix)+all_scores[-1]*mix
            idx=np.argsort(-score,axis=1,kind='stable')[:,:16]
            top=np.take_along_axis(score,idx,axis=1)
            hits=np.take_along_axis(labels,idx,axis=1)
            for threshold in np.arange(5,96,2)/100:
                mask=top>=threshold
                mask[:,0]=True
                tp=int((hits&mask).sum())
                candidates.append(dict(source=k,mix=mix,threshold=float(threshold),
                    micro_f1=2*tp/(total+int(mask.sum())),precision=tp/int(mask.sum()),recall=tp/total))
    return max(candidates,key=lambda c:c['micro_f1']),candidates

def output(data,head,cfg,vocab):
    all_scores=scores(data,head)
    score=(1-cfg['mix'])*all_scores[cfg['source']]+cfg['mix']*all_scores[-1]
    selected=choose(score,cfg['threshold'])
    result=[]
    for mask,weights,numeric in zip(selected,data['weights'],data['numeric'],strict=True):
        items=[dict(name=vocab[i],weight_g=max(0.,float(weights[i]))) for i in np.flatnonzero(mask)]
        obj=reconcile_weights(dict(items=items,**{k:round(max(0.,float(v)),1) for k,v in zip(TARGET_KEYS,numeric)}))
        assert 1<=len(items)<=16 and abs(sum(i['weight_g'] for i in obj['items'])-obj['total_weight_g'])<.001
        result.append(obj)
    return result

def evaluate(split,data,head,cfg,vocab):
    records=rows(split)
    assert data['ids'].tolist()==[r['dish_id'] for r in records]
    old=[json.loads(l) for l in (ROOT/'final_results_v3_20261119'/f'b_{split}_predictions.jsonl').read_text(encoding='utf8').splitlines()]
    old={r['dish_id']:r['parsed'] for r in old}
    pred=output(data,head,cfg,vocab)
    baseline=[old[r['dish_id']] for r in records]
    def measure(objects):
        return ingredient_f1([[i['name'] for i in o['items']] for o in objects],names(records))
    metrics=dict(original=measure(baseline),updated=measure(pred))
    metrics['max_numeric_difference']={k:max(abs(a[k]-b[k]) for a,b in zip(pred,baseline)) for k in TARGET_KEYS}
    (HERE/f'{split}_predictions.jsonl').write_text(''.join(json.dumps(dict(dish_id=r['dish_id'],parsed=p),allow_nan=False)+'\n' for r,p in zip(records,pred)),encoding='utf8')
    (HERE/f'{split}_metrics.json').write_text(json.dumps(metrics,indent=2))
    print(split,metrics,flush=True)

def train():
    vocab=json.loads((ROOT/'ingredients.json').read_bytes())
    train_data=dict(np.load(HERE/'train.npz'))
    val=dict(np.load(HERE/'val.npz'))
    assert set(train_data['ids']).isdisjoint(val['ids'])
    assert train_data['ids'].tolist()==[r['dish_id'] for r in rows('train')]
    labels=np.array([[name in row for name in vocab] for row in names(rows('train'))],float)
    head=fit(train_data,labels)
    cfg,grid=search(val,head,names(rows('val')),vocab)
    np.savez_compressed(HERE/'head.npz',**head)
    (HERE/'grid.json').write_text(json.dumps(grid,indent=2))
    freeze=dict(config=cfg,head=sha(HERE/'head.npz'),source=sha(Path(__file__)),extract=sha(HERE/'extract.py'),
                dependencies={k:sha(ROOT/k) for k in ['ingredients.json','checkpoints_lora_mt_normalized/best_model.pt','model_lora.py','predict.py','constrained_caption.py']})
    (HERE/'freeze.json').write_text(json.dumps(freeze,indent=2))
    print(cfg)
    evaluate('val',val,head,cfg,vocab)

def load():
    freeze=json.loads((HERE/'freeze.json').read_bytes())
    if freeze['head']!=sha(HERE/'head.npz') or freeze['source']!=sha(Path(__file__)) or freeze['extract']!=sha(HERE/'extract.py'):
        raise ValueError('F1 artifact mismatch')
    for k,v in freeze['dependencies'].items():
        if sha(ROOT/k)!=v: raise ValueError(k)
    return _load_b('checkpoints_lora_mt_normalized'),dict(np.load(HERE/'head.npz')),freeze['config']

def predict_nutrition(image_path):
    from PIL import Image
    state,head,cfg=load()
    with Image.open(image_path) as image:
        data=encode([image],state)
    return output(data,head,cfg,state['vocab'])[0]

if __name__=='__main__':
    import sys
    if sys.argv[1]=='--train':
        if (HERE/'freeze.json').exists(): raise RuntimeError('Use a fresh directory')
        train()
    else:
        print(json.dumps(predict_nutrition(sys.argv[1]),indent=2,allow_nan=False))
