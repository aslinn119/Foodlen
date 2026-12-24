"""Train global and ingredient-specific spatial classifiers on frozen features."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .visual import ROOT,HERE,DEVICE,rows
from ingredient_plus.model import scores,sha

MODES = ('mean','attention','balanced','asymmetric')
VOCAB = json.loads((ROOT/'ingredients.json').read_bytes())


def save(name,obj):
    (HERE/name).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')


def features(data):
    local = torch.as_tensor(data['local'],device=DEVICE).float()
    pooled = torch.as_tensor(data['pooled'],device=DEVICE).float()
    return local,pooled


def load_split(split):
    data = dict(np.load(HERE/f'{split}.npz'))
    records = rows(split)
    assert data['ids'].tolist()==[r['dish_id'] for r in records]
    labels = [{it['name'] for it in r['target']['items']} for r in records]
    target = np.array([[name in s for name in VOCAB] for s in labels],dtype=np.float32)
    return data,torch.tensor(target,device=DEVICE),sum(map(len,labels))


def base_scores(data,head):
    parts = scores(data,head)
    return .25*parts[2]+.75*parts[-1]


class Classifier(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode = mode
        self.local = nn.Sequential(nn.Linear(768,192),nn.GELU(),nn.Dropout(.25))
        self.global_cls = nn.Sequential(nn.Dropout(.4),nn.Linear(768,len(VOCAB)))
        self.evidence = nn.Linear(192,len(VOCAB))
        if mode!='mean':
            self.attention = nn.Linear(192,len(VOCAB))

    def forward(self,local,pooled):
        if self.mode=='mean':
            visual = self.evidence(self.local(local.mean(dim=1)))
        else:
            hidden = self.local(local)
            weights = self.attention(hidden).softmax(dim=1)
            visual = (weights*self.evidence(hidden)).sum(dim=1)
        return self.global_cls(pooled)+visual


def normalize(local,pooled,stats):
    return ((local-stats['lm'])/stats['ls']).clamp(-6,6), ((pooled-stats['gm'])/stats['gs']).clamp(-6,6)


def infer(net,x,z):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(x[i:i+64],z[i:i+64]) for i in range(0,len(z),64)])


def log_weight(counts,mode):
    if mode=='balanced':
        return (100/counts.clamp_min(1)).sqrt().clamp(1,5).log()
    return torch.zeros_like(counts)


def fit(mode,seed,x,z,y,vx,vz,epochs):
    torch.manual_seed(seed)
    net = Classifier(mode).to(DEVICE)
    counts = y.sum(0)
    prior = (counts+.5)/(len(y)+1)
    weight = (100/counts.clamp_min(1)).sqrt().clamp(1,5) if mode=='balanced' else torch.ones_like(prior)
    with torch.no_grad():
        net.global_cls[-1].bias.copy_(torch.logit(prior)+weight.log())
    opt = torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.04)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0001)
    traces = []
    for epoch in range(epochs):
        net.train()
        order = torch.randperm(len(y),device=DEVICE)
        total = torch.zeros((),device=DEVICE)
        for ix in order.split(96):
            target = y[ix]
            opt.zero_grad(set_to_none=True)
            logits = net(x[ix],z[ix])
            if mode=='asymmetric':
                p = logits.sigmoid()
                loss = -(target*F.logsigmoid(logits)+(1-target)*p.detach().square()*F.logsigmoid(-logits)).mean()
            else:
                loss = F.binary_cross_entropy_with_logits(logits,target,pos_weight=weight)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            total += loss.detach()*len(ix)
        scheduler.step()
        traces.append(float(total/len(y)))
    if not np.isfinite(traces).all():
        raise FloatingPointError(mode)
    logits = infer(net,vx,vz)-weight.log()
    return net.state_dict(),logits.cpu().numpy(),traces


def select(base,models,truth,total):
    grid = []
    for name,pred in models.items():
        for mix in ([0] if name=='previous' else [.25,.5,.75,1.]):
            values = (1-mix)*base+mix*pred
            order = np.argsort(-values,axis=1,kind='stable')[:,:16]
            top = np.take_along_axis(values,order,axis=1)
            hits = np.take_along_axis(truth,order,axis=1)
            for threshold in ([.37] if not mix else np.arange(10,61)/100):
                mask = top>=threshold
                mask[:,0] = True
                tp = int((hits*mask).sum())
                n = int(mask.sum())
                grid.append(dict(mode=name,mix=mix,threshold=float(threshold),micro=2*tp/(total+n),
                                 precision=tp/n,recall=tp/total))
    previous = grid[0]
    eligible = [r for r in grid if r['precision']>=previous['precision'] and r['recall']>=previous['recall']]
    def rank(r):
        from ingredient_plus.model import choose
        values = (1-r['mix'])*base+r['mix']*models[r['mode']]
        mask = choose(values,r['threshold'])
        macro = (2*(mask*truth).sum(0)/np.maximum(1,mask.sum(0)+truth.sum(0))).mean()
        return r['micro'],macro
    winner = max(eligible,key=rank)
    save('selection.json',dict(grid=grid,eligible=len(eligible),chosen=winner))
    print('selection',previous,winner,'eligible',len(eligible),flush=True)
    return winner


def main():
    if (HERE/'freeze.json').exists():
        raise RuntimeError('Use a fresh directory for training')
    protocol = json.loads((HERE/'protocol.json').read_bytes())
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    train,y,_ = load_split('train')
    val,truth,total = load_split('val')
    assert set(train['ids']).isdisjoint(val['ids'])
    x,z = features(train)
    vx,vz = features(val)
    stats = dict(lm=x.mean((0,1)),ls=x.std((0,1)).clamp_min(.0001),gm=z.mean(0),gs=z.std(0).clamp_min(.0001))
    x,z = normalize(x,z,stats)
    vx,vz = normalize(vx,vz,stats)
    base = base_scores(val,dict(np.load(ROOT/'ingredient_plus/head.npz')))
    models = {'previous':base}
    losses = {}
    for mode in MODES:
        weights,logits,losses[mode] = [],[],[]
        for seed in protocol['seeds']:
            state,values,curve = fit(mode,seed,x,z,y,vx,vz,protocol['epochs'])
            print(mode,seed,round(curve[0],5),round(curve[-1],5),flush=True)
            weights.append(state)
            logits.append(values)
            losses[mode].append(curve)
        models[mode] = 1/(1+np.exp(-np.clip(np.mean(logits,axis=0),-40,40)))
        torch.save(dict(stats=stats,weights=weights,log_weight=log_weight(y.sum(0),mode)),HERE/f'{mode}.pt')
    models['ensemble'] = np.mean([models[k] for k in MODES],axis=0)
    save('losses.json',losses)
    winner = select(base,models,truth.cpu().numpy(),total)
    modes = list(MODES) if winner['mode']=='ensemble' else [winner['mode']] if winner['mix'] else []
    files = [HERE/(k+'.pt') for k in modes]
    files += [HERE/f for f in ['protocol.json','train.py','visual.py','selection.json','losses.json','predict.py']]
    files += [ROOT/f for f in ['ingredient_plus/freeze.json','clip_model/config.json']]
    save('freeze.json',dict(chosen=winner,modes=modes,files={f.relative_to(ROOT).as_posix():sha(f) for f in files}))


if __name__=='__main__':
    main()
