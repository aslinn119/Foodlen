"""Spatial evidence heads with a smooth maximum and positive-class reweighting."""
from pathlib import Path
import json,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ingredient_local.train import VOCAB, normalize, features, Classifier, base_scores, infer
from ingredient_local.visual import ROOT, DEVICE, rows
from ingredient_plus.model import choose,sha

HERE = Path(__file__).resolve().parent
PRIOR = ROOT/'ingredient_local'


class Spatial(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode = mode
        self.proj = nn.Sequential(nn.Linear(768,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.25))
        self.local = nn.Linear(256,len(VOCAB))
        self.global_head = nn.Sequential(nn.Dropout(.4),nn.Linear(768,len(VOCAB)))

    def forward(self,x,z):
        logits = self.local(self.proj(x))
        if self.mode=='smooth':
            evidence = torch.logsumexp(logits,dim=1)-math.log(logits.shape[1])
        else:
            evidence = logits.topk(6,dim=1).values.mean(1)
        return self.global_head(z)+evidence


def read_data(split,stats):
    data = dict(np.load(HERE/f'{split}.npz'))
    records = rows(split)
    assert data['ids'].tolist()==[r['dish_id'] for r in records]
    names = [{item['name'] for item in r['target']['items']} for r in records]
    y = torch.tensor([[k in s for k in VOCAB] for s in names],device=DEVICE,dtype=torch.float32)
    x,z = normalize(*features(data),stats)
    return data,x,z,y,sum(map(len,names))


def fit(x,z,y,mode,seed):
    torch.manual_seed(seed)
    model=Spatial(mode).to(DEVICE)
    counts=y.sum(0)
    offset=(120/counts.clamp_min(1)).pow(.65).clamp(1,8).log()
    with torch.no_grad():
        model.global_head[-1].bias.copy_(torch.logit((counts+.5)/(len(y)+1))+offset)
    optim=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.04)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optim,24,eta_min=.0001)
    curve=[]
    for _ in range(24):
        total=torch.zeros((),device=DEVICE)
        for ix in torch.randperm(len(y),device=DEVICE).split(96):
            optim.zero_grad(set_to_none=True)
            logits=model(x[ix],z[ix])
            loss=F.binary_cross_entropy_with_logits(logits,y[ix],pos_weight=offset.exp())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optim.step()
            total+=loss.detach()*len(ix)
        scheduler.step()
        curve.append(float(total/len(y)))
    return model.eval(),offset,curve


def selection(old,probs,truth,total,tail):
    grid=[]
    for name,values in probs.items():
        for mix in ([0] if name=='prior' else [.1,.2,.3,.4]):
            score=old*(1-mix)+mix*values
            for discount in (0,.025,.05,.075):
                adjusted=score+discount*tail
                for t in ([.32] if mix==0 else [.28,.30,.32,.34,.36]):
                    mask=choose(adjusted,t)
                    tp=int((truth*mask).sum())
                    n=int(mask.sum())
                    tail_hits=int((truth*mask*tail).sum())
                    tail_f=2*tail_hits/max(1,int(((truth+mask)*tail).sum()))
                    grid.append(dict(name=name,mix=mix,discount=discount,threshold=t,
                                     precision=tp/n,recall=tp/total,micro=2*tp/(n+total),tail=tail_f,
                                     tail_hits=tail_hits))
    baseline=grid[0]
    assert abs(baseline['micro']-.4834592341755666)<1e-8
    valid=[r for r in grid if all(r[k]>=baseline[k] for k in ['micro','precision','recall','tail','tail_hits'])]
    best=max(valid,key=lambda r:r['micro']+.15*r['tail'])
    return dict(grid=grid,baseline=baseline,chosen=best,eligible=len(valid))


def main():
    if (HERE/'freeze.json').exists():
        raise RuntimeError('Please use an empty experiment folder')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=True
    block=torch.load(PRIOR/'balanced.pt',map_location=DEVICE,weights_only=True)
    train,x,z,y,_=read_data('train',block['stats'])
    val,vx,vz,truth,total=read_data('val',block['stats'])
    assert set(train['ids']).isdisjoint(val['ids'])
    base=base_scores(val,dict(np.load(ROOT/'ingredient_plus/head.npz')))
    previous=[]
    for state in block['weights']:
        net=Classifier('balanced').to(DEVICE)
        net.load_state_dict(state)
        previous.append(infer(net,vx,vz))
    prior=.75*base+.25*(torch.stack(previous).mean(0)-block['log_weight']).sigmoid().cpu().numpy()
    probs={'prior':prior}
    history={}
    for mode in ['smooth','top6']:
        outputs,weights,history[mode]=[],[],[]
        for seed in (31,71,113):
            net,offset,curve=fit(x,z,y,mode,seed)
            history[mode].append(curve)
            weights.append(net.state_dict())
            outputs.append(infer(net,vx,vz))
            print(mode,seed,curve[0],curve[-1],flush=True)
        probs[mode]=(torch.stack(outputs).mean(0)-offset).sigmoid().cpu().numpy()
        torch.save(dict(weights=weights,offset=offset),HERE/f'{mode}.pt')
    probs['both']=(probs['smooth']+probs['top6'])/2
    tail=(y.sum(0)<=20).cpu().numpy()
    result=selection(prior,probs,truth.cpu().numpy(),total,tail)
    print(result['baseline'],result['chosen'],result['eligible'],flush=True)
    (HERE/'selection.json').write_text(json.dumps(result,indent=2))
    (HERE/'losses.json').write_text(json.dumps(history,indent=2))
    mode=result['chosen']['name']
    modes=['smooth','top6'] if mode=='both' else [] if mode=='prior' else [mode]
    files=[HERE/name for name in ['train.py','predict.py','protocol.json','selection.json','losses.json']]
    files+=[HERE/f'{name}.pt' for name in modes]+[PRIOR/'freeze.json']
    freeze=dict(config=result['chosen'],tail=tail.tolist(),modes=modes,
                hashes={p.relative_to(ROOT).as_posix():sha(p) for p in files})
    (HERE/'freeze.json').write_text(json.dumps(freeze,indent=2))


if __name__=='__main__':
    main()
