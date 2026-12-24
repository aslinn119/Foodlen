"""Paired comparisons grouped by UTC date derived from dish IDs."""
from collections import Counter
import numpy as np
from .evaluate import read,names,HERE,ROOT,json


def counts(a,b):
    return [len(a&b),len(a-b),len(b-a)]


def f1(arr):
    tp,fp,fn = np.moveaxis(arr,-1,0)
    return 2*tp/np.maximum(1,2*tp+fp+fn)


def summarize(split):
    frequency=Counter(k for row in names([r['target'] for r in read(ROOT/'annotations/train.jsonl')]) for k in row)
    tail={k for k,n in frequency.items() if n<=20}
    refs=read(ROOT/'annotations'/f'{split}.jsonl')
    ids=[r['dish_id'] for r in refs]
    truth=names([r['target'] for r in refs])
    days=np.array([int(k.split('_')[-1])//86400 for k in ids])
    groups=np.unique(days)
    results={'tail_classes':len(tail),'dates':len(groups)}
    paired=[]
    for model,folder in [('previous',ROOT/'ingredient_spatial'),('new',HERE)]:
        preds=read(folder/f'{split}_predictions.jsonl')
        assert [r['dish_id'] for r in preds]==ids
        pred=names([r['parsed'] for r in preds])
        all_rows=np.array([counts(p,y) for p,y in zip(pred,truth)])
        paired.append(np.stack([all_rows[days==d].sum(0) for d in groups]))
        table={}
        for key,arr in [('all',all_rows),('complex',all_rows[[len(y)>=5 for y in truth]]),
                        ('tail',np.array([counts(p&tail,y&tail) for p,y in zip(pred,truth)]))]:
            tp,fp,fn=map(int,arr.sum(0))
            table[key]=dict(tp=tp,fp=fp,fn=fn,micro=float(f1(arr.sum(0))),precision=tp/max(1,tp+fp),
                            recall=tp/max(1,tp+fn),images=len(arr))
        results[model]=table
    draw=np.random.default_rng(2027).integers(0,len(groups),(5000,len(groups)))
    deltas=[f1(t[draw].sum(1)) for t in paired]
    results['day_bootstrap_delta_95']=np.quantile(deltas[1]-deltas[0],[.025,.975]).tolist()
    results['days_improved']=int((f1(paired[1])>f1(paired[0])).sum())
    return results


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run verification without -O')
    for split in ('val','test'):
        result=summarize(split)
        target=HERE/f'{split}_groups.json'
        if target.exists():
            assert json.loads(target.read_bytes())==result
        else:
            target.write_text(json.dumps(result,indent=2))
        print(split,result)
