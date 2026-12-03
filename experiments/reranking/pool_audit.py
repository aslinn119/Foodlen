"""Recompute pool diagnostics and optionally prepare two anonymous review packets."""
import argparse
import csv
import json
import random
import shutil
from pathlib import Path

import numpy as np
from entities import extract

ROOT = Path(__file__).resolve().parent


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]


def csv_file(path, columns, records):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(records)


def review(fresh, dataset, destination):
    destination.mkdir(parents=True, exist_ok=False)
    key = []
    for reviewer, seed in [('A', 312), ('B', 418)]:
        folder = destination/reviewer
        folder.mkdir()
        rng = random.Random(seed)
        items = fresh.copy()
        rng.shuffle(items)
        images, captions = [], []
        for number, row in enumerate(items, 1):
            name = f'{number:03}.jpg'
            shutil.copyfile(dataset/row['image_id'], folder/name)
            images.append([name, '', ''])
            # Include every distinct pool caption to measure the human-rated ceiling.
            choices = list(dict.fromkeys(row['pool']))
            rng.shuffle(choices)
            for i, caption in enumerate(choices, 1):
                captions.append([name, i, caption, '', '', '', ''])
                key.append([reviewer, name, i, row['image_id'], caption])
        csv_file(folder/'1_images.csv', ['image','main_visible_foods','ambiguous'], images)
        csv_file(folder/'2_captions.csv', ['image','id','caption','main_food_correct',
                 'supported_entities','contradicted_entities','uncertain_entities'], captions)
    csv_file(destination/'organizer_key.csv', ['reviewer','image','id','source','caption'], key)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--review', type=Path)
    parser.add_argument('--dataset', type=Path)
    args = parser.parse_args()
    data = rows(ROOT/'results/pool_study.jsonl')
    old = rows(ROOT/'results/clip_candidates.jsonl')
    annotations = rows(ROOT/'review/human_annotations.jsonl')
    assert len(data) == len({r['image_id'] for r in data}) == 140
    fresh = [r for r in data if r['split'] == 'fresh']
    assert len(fresh) == 40 and not {r['image_id'] for r in fresh} & {r['image_id'] for r in old}
    audit = [r for r in data if r['split'] == 'historical']
    scores = {}
    diagnostics = {}
    for row, ann, prev in zip(audit, annotations, old[100:], strict=True):
        assert row['image_id'] == ann['image_id'] == prev['image_id']
        assert row['pool'][:4] == [c['caption'] for c in prev['candidates']]
        if not ann['eligible']:
            continue
        visible, uncertain = set(ann['visible']), set(ann['uncertain'])
        claims = [set(extract(c)) for c in row['pool']]
        for method, idx in row['chosen'].items():
            pred = claims[idx]
            scores.setdefault(method, []).append([len(pred & visible), len(pred-visible-uncertain),
                                                   len(visible), len(pred & uncertain)])
        for size in [4, 5, 9]:
            hits = [bool(p & visible) for p in claims[:size]]
            selected = max(range(size), key=row['global_scores'].__getitem__)
            label = 'selected_hit' if hits[selected] else 'missed_by_ranker' if any(hits) else 'no_hit_in_pool'
            counts = diagnostics.setdefault(size, {})
            counts[label] = counts.get(label, 0) + 1
    def metrics(counts):
        tp, fp, visible, _ = counts.T
        return np.stack([fp/(tp+fp), tp/visible], axis=-1)
    n = len(scores['beam_clip'])
    assert n == 99
    indices = np.random.default_rng(20261203).integers(n, size=(5000,n))
    arrays = {k:np.asarray(v) for k,v in scores.items()}
    base = metrics(arrays['beam_clip'][indices].sum(axis=1))
    methods = {}
    for method, arr in arrays.items():
        diff = metrics(arr[indices].sum(axis=1)) - base
        methods[method] = dict(counts=arr.sum(axis=0).tolist(), point=metrics(arr.sum(axis=0)).tolist(),
                               delta_ci95=np.quantile(diff,[.025,.975],axis=0).tolist())
    print(json.dumps(dict(n=n, diagnostics=diagnostics, methods=methods), indent=2))
    if args.review:
        review(fresh, args.dataset, args.review)


if __name__ == '__main__':
    main()
