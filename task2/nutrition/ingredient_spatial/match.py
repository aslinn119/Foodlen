"""Compare trained heads at the same validation recall as the previous model."""
from .train import HERE,PRIOR,ROOT,read_data,Spatial,Classifier,infer,base_scores,choose,sha,DEVICE,torch,np,json


def main():
    if (HERE/'matched.json').exists():
        raise RuntimeError('Already frozen')
    block=torch.load(PRIOR/'balanced.pt',map_location=DEVICE,weights_only=True)
    val,x,z,y,total=read_data('val',block['stats'])
    truth=y.cpu().numpy().astype(bool)
    tail=np.array(json.loads((HERE/'freeze.json').read_bytes())['tail'])
    prior=base_scores(val,dict(np.load(ROOT/'ingredient_plus/head.npz')))
    def logits(model,weights,offset):
        out=[]
        for item in weights:
            model.load_state_dict(item)
            out.append(infer(model,x,z))
        return (torch.stack(out).mean(0)-offset).sigmoid().cpu().numpy()
    previous=.75*prior+.25*logits(Classifier('balanced').to(DEVICE),block['weights'],block['log_weight'])
    baseline=json.loads((HERE/'selection.json').read_bytes())['baseline']
    required=round(total*baseline['recall'])
    prob={}
    for mode in ('smooth','top6'):
        head=torch.load(HERE/f'{mode}.pt',map_location=DEVICE,weights_only=True)
        prob[mode]=logits(Spatial(mode).to(DEVICE),head['weights'],head['offset'])
    prob['both']=(prob['smooth']+prob['top6'])/2
    grid=[baseline]
    for name,values in prob.items():
        for mix in (.1,.2,.3,.4):
            for discount in (0,.025,.05,.075):
                scores=(1-mix)*previous+mix*values+discount*tail
                order=np.argsort(-scores,axis=1,kind='stable')[:,:16]
                hits=np.take_along_axis(truth,order,axis=1)
                needed=required-int(hits[:,0].sum())
                available=np.take_along_axis(scores,order,axis=1)[:,1:][hits[:,1:]]
                if len(available)<needed or needed<1:
                    continue
                threshold=float(np.sort(available)[-needed])-1e-6
                mask=choose(scores,threshold)
                tp=int((mask&truth).sum())
                n=int(mask.sum())
                tail_hits=int((truth&mask&tail).sum())
                tail_f=2*tail_hits/max(1,int(mask[:,tail].sum()+truth[:,tail].sum()))
                grid.append(dict(name=name,mix=mix,discount=discount,threshold=threshold,
                         precision=tp/n,recall=tp/total,micro=2*tp/(n+total),tail=tail_f,tail_hits=tail_hits))
    valid=[r for r in grid if all(r[k]>=baseline[k] for k in ['micro','precision','recall','tail','tail_hits'])]
    best=max(valid,key=lambda r:r['micro']+.15*r['tail'])
    print('eligible',len(valid),'best',best,'max',max(grid,key=lambda r:r['micro']))
    modes=['smooth','top6'] if best['name']=='both' else [] if best['name']=='prior' else [best['name']]
    deps=[HERE/f for f in ['match.py','train.py','matched_predict.py','freeze.json','selection.json','protocol.json']]
    deps+=[HERE/f'{name}.pt' for name in modes]+[PRIOR/'freeze.json']
    (HERE/'matched.json').write_text(json.dumps(dict(config=best,grid=grid,modes=modes,tail=tail.tolist(),
          hashes={p.relative_to(ROOT).as_posix():sha(p) for p in deps}),indent=2))


if __name__=='__main__':
    main()
