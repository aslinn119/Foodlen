"""Score completed independent forms per reviewer. Never impute missing judgments."""
import argparse
import csv
import json
from pathlib import Path


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def labels(value):
    if not value.strip():
        raise ValueError('Complete all entity fields; use - for an empty set.')
    return {s.strip().casefold() for s in value.split(';') if s.strip() != '-'}


def score(packet):
    data = Path(__file__).resolve().parent/'results/pool_study.jsonl'
    fresh = [r for r in map(json.loads, data.read_text(encoding='utf8').splitlines())
             if r['split'] == 'fresh']
    key = read_csv(packet/'organizer_key.csv')
    result = {}
    for reviewer in ['A','B']:
        folder = packet/reviewer
        mapping = {(r['source'], r['caption']):(r['image'],r['id'])
                   for r in key if r['reviewer'] == reviewer}
        forms = read_csv(folder/'2_captions.csv')
        ratings = {(r['image'],r['id']):r for r in forms}
        images = {r['image']: labels(r['main_visible_foods']) for r in read_csv(folder/'1_images.csv')}
        expected = {(r['image_id'], c) for r in fresh for c in r['pool']}
        if set(mapping) != expected or set(mapping.values()) != set(ratings) or len(forms) != len(expected):
            raise ValueError('Incomplete or duplicated candidate forms')
        for (source, caption), item in mapping.items():
            form = ratings[item]
            if form['caption'] != caption or form['main_food_correct'] not in ['0','1','?']:
                raise ValueError(f'Invalid or incomplete judgment: {reviewer} {item}')
            groups = [labels(form[k]) for k in ['supported_entities','contradicted_entities','uncertain_entities']]
            if sum(map(len, groups)) != len(set.union(*groups)):
                raise ValueError(f'Overlapping entity labels: {reviewer} {item}')
        results = {}
        for method in fresh[0]['chosen']:
            supported = contradicted = uncertain = matched = total_main = 0
            for row in fresh:
                cap = row['pool'][row['chosen'][method]]
                item = mapping[row['image_id'], cap]
                form = ratings[item]
                yes = labels(form['supported_entities'])
                supported += len(yes)
                contradicted += len(labels(form['contradicted_entities']))
                uncertain += len(labels(form['uncertain_entities']))
                main = images[item[0]]
                matched += len(yes & main)
                total_main += len(main)
            total = supported + contradicted + uncertain
            results[method] = dict(claims=total, contradicted=contradicted, uncertain=uncertain,
                                   contradiction_rate=contradicted/total if total else None,
                                   uncertain_rate=uncertain/total if total else None,
                                   main_recall=matched/total_main if total_main else None)
        result[reviewer] = results
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('packet', type=Path)
    print(json.dumps(score(parser.parse_args().packet), indent=2))
