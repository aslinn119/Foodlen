"""Evaluate once with frozen parameters. Use a fresh output directory for a replay."""
import sys
import json
from pathlib import Path
from .model import rows,ROOT,HERE
from .model import Session


def run(destination):
    splits={k:rows(k) for k in ('train','val','test')}
    all_ids=[r['dish_id'] for records in splits.values() for r in records]
    assert len(set(all_ids))==len(all_ids)
    session=Session()
    destination.mkdir(exist_ok=True)
    for split in ('val','test'):
        records=splits[split]
        paths=[ROOT/r['image'] for r in records]
        outputs=list(session.predict_many(paths))
        assert len(outputs)==len(paths)
        with (destination/f'{split}_predictions.jsonl').open('x',encoding='utf8') as f:
            for r,obj in zip(records,outputs,strict=True):
                f.write(json.dumps(dict(dish_id=r['dish_id'],parsed=obj),allow_nan=False)+'\n')
        print('live images',split,len(outputs),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
