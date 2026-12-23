"""Ingredient-aware reranking with development-only normalization and selection."""
import json
import numpy as np
from entities import extract, ALIASES
from multi_objective import ROOT, RESULTS, read, features, evaluate

# Only map explicit ingredients, avoiding accidental matches like "goat cheese" -> meat.
GROUPS = {
    'tomato':'cherry tomatoes|tomatoes|sun dried tomatoes', 'carrot':'carrot|baby carrots',
    'leafy_green':'arugula|mixed greens|spinach (raw)|spinach (cooked)|kale|lettuce|chard|bok choy',
    'meat':'chicken|chicken thighs|chicken breast|grilled chicken|pork|beef|steak|ground turkey',
    'rice':'white rice|brown rice|country rice|fried rice|wild rice',
    'fish':'fish|salmon|tuna|cod', 'potato':'potatoes|roasted potatoes|hash browns',
    'egg':'scrambled eggs|eggs|egg whites', 'nut':'almonds|pecans|walnuts',
    'cheese':'parmesan cheese|cream cheese|feta cheese|cottage cheese|cheese|blue cheese|goat cheese|mozzarella cheese',
    'orange':'mandarin oranges|orange|orange with peel', 'noodle':'rice noodles|pasta',
    'bread':'bagels|croutons|wheat bread', 'bean':'green beans|white beans|black beans',
    'yogurt':'greek yogurt|yogurt|frozen yogurt', 'ice_cream':'ice cream cones',
    'banana':'banana with peel', 'corn':'corn|corn on the cob', 'chili':'jalapenos|chili',
    'squash':'squash|zucchini|chayote squash', 'melon':'watermelon|cantaloupe|honeydew melons',
    'mango':'mangos', 'pea':'snow peas', 'oat':'oatmeal', 'radish':'radishes|turnips',
}


def evidence(data, rows):
    names = data['clip']
    vocab = data['task2']
    images = [data['images'][r['image_id']] for r in rows]
    task = np.asarray([v['task2'] for v in images])
    clip = np.asarray([v['clip'] for v in images])
    # Remove image-wide similarity shifts before per-entity standardization.
    clip -= clip.mean(axis=1, keepdims=True)
    mapped = {}
    for name in names:
        aliases = GROUPS[name].split('|') if name in GROUPS else ALIASES[name]
        indices = [vocab.index(a) for a in aliases if a in vocab]
        if indices:
            mapped[name] = task[:, indices].max(axis=1)
    tune = np.array([r['split'] == 'tune' for r in rows])
    def standardize(values):
        dev = values[tune]
        return np.clip((values-dev.mean(axis=0))/dev.std(axis=0).clip(min=1e-6), -3, 3)
    visual = standardize(clip)
    auxiliary = np.zeros_like(visual)
    fused = visual.copy()
    for name, values in mapped.items():
        idx = names.index(name)
        auxiliary[:, idx] = standardize(values)
        fused[:, idx] = (visual[:, idx] + auxiliary[:, idx])/2
    return names, mapped, dict(task=auxiliary, prompt=visual, fused=fused)


def adjustment(claims, scores, penalty_only=False):
    # Normalize by number of mentions to avoid a linear reward for longer captions.
    if not claims:
        return 0.
    values = scores[claims]
    if penalty_only:
        values = np.minimum(values, 0)
    return float(values.mean())


def reference_f1(rows, choices):
    hits = predicted = actual = 0
    for row, idx in zip(rows, choices, strict=True):
        ref = set(extract(row['reference']))
        pred = set(extract(row['pool'][idx]))
        hits += len(ref & pred)
        actual += len(ref)
        predicted += len(pred)
    return 2*hits/(predicted+actual)


def main():
    rows = read(RESULTS/'extension.jsonl') + read(RESULTS/'pool_study.jsonl')
    prev = read(RESULTS/'multi_choices.jsonl')
    gen = read(RESULTS/'generation_scores.jsonl')
    weights = json.loads((RESULTS/'multi_objective.json').read_text())['best']['weights']
    assert len(rows) == len({r['image_id'] for r in rows}) == 540
    for row, old, score in zip(rows, prev, gen, strict=True):
        assert row['image_id'] == old['image_id'] == score['image_id']
        row.update(score)
        row['indices'] = {m:old['indices'][m] for m in ['A','B','C','D','F']}
    data = json.loads((RESULTS/'ingredient_evidence.json').read_text())
    names, mapped, evidence_sets = evidence(data, rows)
    base = np.stack([np.asarray(weights) @ features(r) for r in rows])
    assert np.array_equal(base.argmax(1), [r['indices']['F'] for r in rows])
    claims = [[[names.index(e) for e in extract(c)] for c in r['pool']] for r in rows]
    assert all(r['split']=='tune' for r in rows[:100])
    assert all(r['split']!='tune' for r in rows[100:])
    changes = {}
    for method, scores in evidence_sets.items():
        changes[method] = np.array([[adjustment(c, s) for c in pool]
                                    for pool, s in zip(claims, scores, strict=True)])
    changes['penalty'] = np.array([[adjustment(c, s, True) for c in pool]
                                   for pool, s in zip(claims, evidence_sets['fused'], strict=True)])
    grid = {}
    for strength in [0., .005, .01, .02, .04, .08]:
        chosen = (base[:100] + strength*changes['fused'][:100]).argmax(1)
        grid[strength] = reference_f1(rows[:100], chosen)
    strength = max(grid, key=grid.get)
    # If the development baseline wins, keep it and report a fixed nonzero ablation.
    probe = strength or .02
    for method, delta in changes.items():
        chosen = (base + probe*delta).argmax(1)
        for row, idx in zip(rows, chosen, strict=True):
            row['indices'][method] = int(idx)
    for i, row in enumerate(rows):
        flags = features(row)[3:]
        original = row['indices']['F']
        allowable = (flags >= flags[:, original:original+1]).all(axis=0)
        scores = base[i] + probe * changes['fused'][i]
        row['indices']['guarded'] = int(np.argmax(np.where(allowable, scores, -np.inf)))
    records = []
    for i, row in enumerate(rows):
        # A short fallback requires two agreeing detectors and no strong candidate mention.
        fallback = row['indices']['fused']
        strong = [j for j, name in enumerate(names) if name in mapped
                  and mapped[name][i] >= .75 and evidence_sets['prompt'][i,j] >= 1.5]
        if strong and not any(evidence_sets['fused'][i,j] >= 1 for c in claims[i] for j in c):
            top = max(strong, key=lambda j:evidence_sets['fused'][i,j])
            noun = ALIASES[names[top]][0]
            caption = 'a serving of ' + noun
            if extract(caption) == [names[top]]:
                fallback = len(row['pool'])
                row['pool'].append(caption)
        row['indices']['fallback'] = fallback
        records.append(dict(image_id=row['image_id'], split=row['split'], indices=row['indices'],
                            fallback_caption=row['pool'][9] if fallback==9 else None))
    labels = {a['image_id']:a for a in read(ROOT/'review/human_annotations.jsonl')}
    report = dict(dev_reference_f1=grid, selected=strength, probe=probe, mapped=list(mapped))
    comparisons = {m:['F','C','B'] for m in ['task','prompt','fused','penalty','fallback']}
    comparisons['fallback'].append('fused')
    comparisons['guarded'] = ['A','B','C','F','fused']
    comparisons['fused'].append('A')
    for split in ['historical','validation','fresh']:
        subset = [r for r in rows if r['split']==split]
        result = evaluate(subset, labels if split=='historical' else None, comparisons)
        report[split] = result
        print(split, grid if split=='historical' else '')
        for m, stats in result['metrics'].items():
            stats['changed_vs_F'] = sum(r['pool'][r['indices'][m]] != r['pool'][r['indices']['F']] for r in subset)
            print(m, *(round(v,4) if isinstance(v,float) else v for v in stats.values()))
    (RESULTS/'ingredient_metrics.json').write_text(json.dumps(report, indent=2), encoding='utf8', newline='\n')
    with (RESULTS/'ingredient_choices.jsonl').open('w', encoding='utf8', newline='\n') as f:
        for record in records:
            f.write(json.dumps(record)+'\n')


if __name__ == '__main__':
    main()
