"""Select weights on development captions, then evaluate frozen rules on matched pools."""
import itertools
import json
from pathlib import Path

import numpy as np
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge
from entities import extract

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'


def read(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]


def repeated(caption):
    words = caption.split()
    triples = list(zip(words, words[1:], words[2:]))
    return len(set(triples)) < len(triples)


def features(row):
    return np.array([row['global_scores'], row['generation'], row['local_scores'],
                     [-float(repeated(c)) for c in row['pool']],
                     [-float('<UNK>' in c) for c in row['pool']]])


def select(row, weights):
    return int(np.argmax(np.asarray(weights) @ features(row)))


def tune(rows):
    x = np.stack([features(r) for r in rows])
    refs = {i: [r['reference'].lower()] for i, r in enumerate(rows)}
    # CIDEr document frequencies depend only on references in this split.
    scores = []
    for slot in range(9):
        captions = {i: [r['pool'][slot].lower()] for i, r in enumerate(rows)}
        scores.append(Cider().compute_score(refs, captions)[1])
    utility = np.array(scores).T + 0.1 * (x[:, 3] + x[:, 4])
    trials = []
    for params in itertools.product([.005, .015, .03], [.1, .25, .5],
                                    [.01, .025, .05], [.01, .025, .05]):
        weights = [1, *params]
        indices = np.argmax(np.asarray(weights) @ x, axis=1)
        value = utility[np.arange(len(rows)), indices].mean()
        trials.append(dict(weights=weights, utility=float(value)))
    return max(trials, key=lambda t: t['utility']), trials


def choices(row, weights):
    chosen = row['chosen']
    result = dict(A=4, B=chosen['beam_clip'], C=chosen['plus_greedy'],
                  D=chosen['expanded_clip'], F=select(row, weights))
    for name, component in [('no_global', 0), ('no_generation', 1), ('E', 2),
                            ('no_repeat', 3), ('no_unk', 4)]:
        reduced = weights.copy()
        reduced[component] = 0
        result[name] = select(row, reduced)
    return result


def evaluate(rows, labels=None, comparisons=None):
    n = len(rows)
    refs = {i: [r['reference'].lower()] for i, r in enumerate(rows)}
    rng = np.random.default_rng(20261208)
    draws = rng.integers(n, size=(5000, n))
    if labels:
        eligible = [i for i, r in enumerate(rows) if labels[r['image_id']]['eligible']]
        assert len(eligible) == 99
        sample = rng.integers(len(eligible), size=(5000, len(eligible)))
    report, boots = {}, {}
    for method in rows[0]['indices']:
        caps = [r['pool'][r['indices'][method]] for r in rows]
        pred = {i: [c.lower()] for i, c in enumerate(caps)}
        cider, per_image = Cider().compute_score(refs, pred)
        bleu = Bleu(4).compute_score(refs, pred, verbose=0)[0][-1]
        rouge = Rouge().compute_score(refs, pred)[0]
        repeated_flags = np.array([repeated(c) for c in caps])
        unknown = np.array(['<UNK>' in c for c in caps])
        stats = dict(cider=float(cider), bleu4_pct=float(bleu*100), rouge=float(rouge),
                     repeated=int(repeated_flags.sum()), unk=int(unknown.sum()),
                     words=float(np.mean([len(c.split()) for c in caps])))
        samples = dict(cider=np.asarray(per_image)[draws].mean(1),
                       repeated=repeated_flags[draws].mean(1), unk=unknown[draws].mean(1))
        if labels:
            counts = []
            for i in eligible:
                ann = labels[rows[i]['image_id']]
                visible = set(ann['visible'])
                entities = set(extract(caps[i]))
                counts.append([len(entities & visible), len(entities-visible-set(ann['uncertain'])),
                               len(visible), int(not entities)])
            counts = np.asarray(counts)
            tp, fp, total, empty = counts.sum(0)
            stats.update(unsupported=float(fp/(tp+fp)), recall=float(tp/total),
                         counts=counts.sum(0).tolist())
            hits, errors, denom, _ = counts[sample].sum(1).T
            samples.update(unsupported=errors/(hits+errors), recall=hits/denom)
        report[method] = stats
        boots[method] = samples
    intervals = {}
    if comparisons is None:
        comparisons = {m: ['B', 'C', 'D', 'E', 'no_global', 'no_generation', 'no_repeat', 'no_unk']
                       for m in ['E', 'F']}
    for method, baselines in comparisons.items():
        for base in baselines:
            if method != base:
                intervals[f'{method}-{base}'] = {
                    key: np.quantile(values-boots[base][key], [.025, .975]).tolist()
                    for key, values in boots[method].items()}
    return dict(n=n, metrics=report, paired_ci95=intervals)


def main():
    rows = read(RESULTS/'extension.jsonl') + read(RESULTS/'pool_study.jsonl')
    scores = read(RESULTS/'generation_scores.jsonl')
    assert len(rows) == len({r['image_id'] for r in rows}) == 540
    for row, score in zip(rows, scores, strict=True):
        assert row['image_id'] == score['image_id']
        row.update(score)
    splits = {s: [r for r in rows if r['split'] == s]
              for s in ['tune', 'historical', 'fresh', 'validation']}
    assert list(map(len, splits.values())) == [100, 100, 40, 300]
    manifest = json.loads((RESULTS/'manifest.json').read_text(encoding='utf8'))
    assert [r['image_id'] for r in splits['tune']] == manifest['tune_ids']
    assert [r['image_id'] for r in splits['historical']] == manifest['audit_ids']
    best, trials = tune(splits['tune'])
    for row in rows:
        row['indices'] = choices(row, best['weights'])
    labels = {a['image_id']: a for a in read(ROOT/'review/human_annotations.jsonl')}
    report = dict(best=best, trials=trials)
    for split in ['historical', 'validation', 'fresh']:
        report[split] = evaluate(splits[split], labels if split == 'historical' else None)
        print(split)
        for method, stats in report[split]['metrics'].items():
            print(method, *(round(val, 4) for val in stats.values() if isinstance(val, (float,int))))
    (RESULTS/'multi_objective.json').write_text(json.dumps(report, indent=2), encoding='utf8', newline='\n')
    with (RESULTS/'multi_choices.jsonl').open('w', encoding='utf8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps({k: row[k] for k in ('image_id', 'split', 'indices')}) + '\n')


if __name__ == '__main__':
    main()
