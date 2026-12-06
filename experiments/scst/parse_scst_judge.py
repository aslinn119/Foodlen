"""Parse raw SCST Judge JSON replies into experiments/scst/results/scst_judge_scores.jsonl."""
import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACK_DIR = HERE / 'judge_pack'
RESULTS_DIR = HERE / 'results'
DIMS = ['visual_consistency', 'food_identification', 'detail_accuracy', 'language_quality']
ARMS = ['ce_original', 'ce_continued', 'scst']


def extract_json_obj(raw_text: str):
    txt = raw_text.strip()
    m = re.search(r'\{.*\}', txt, re.S)
    if not m:
        raise ValueError('未找到合法 JSON 对象')
    return json.loads(m.group(0))


def main(raw_dir: Path, out_jsonl: Path):
    key = json.loads((PACK_DIR / 'blind_key.json').read_text(encoding='utf-8'))
    key_map = {r['candidate_id']: r for r in key['mapping']}

    parsed_by_cid = {}
    for cid in sorted(key_map.keys()):
        txt_path = raw_dir / f'{cid}.txt'
        json_path = raw_dir / f'{cid}.json'
        if json_path.exists():
            obj = json.loads(json_path.read_text(encoding='utf-8'))
        elif txt_path.exists():
            obj = extract_json_obj(txt_path.read_text(encoding='utf-8'))
        else:
            raise FileNotFoundError(f'缺少原始回复文件: {cid}.txt 或 {cid}.json')

        if obj.get('candidate_id') != cid:
            raise ValueError(f'{cid} 回复中的 candidate_id 不匹配: {obj.get("candidate_id")}')
        for d in DIMS:
            v = obj.get(d)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1 or v > 5:
                raise ValueError(f'{cid} 的 {d} 必须为 1-5 整数，实际为 {v!r}')
        parsed_by_cid[cid] = obj

    # Expand back to 30 images x 3 arms (storing per-arm + image_id = file_name)
    out_rows = []
    arm_scores = {arm: {d: [] for d in DIMS} for arm in ARMS}
    for cid, meta in key_map.items():
        obj = parsed_by_cid[cid]
        for arm in meta['models']:
            row = {
                'sample_id': meta['sample_id'],
                'image_id': meta['file_name'],
                'model': arm,
                'candidate_id': cid,
                'caption': meta['caption'],
                'visual_consistency': obj['visual_consistency'],
                'food_identification': obj['food_identification'],
                'detail_accuracy': obj['detail_accuracy'],
                'language_quality': obj['language_quality'],
                'reasons': obj.get('reasons', {}),
                'explicit_conflicts': obj.get('explicit_conflicts', []),
                'unverifiable_from_image': obj.get('unverifiable_from_image', []),
                'visible_but_omitted': obj.get('visible_but_omitted', []),
                'suspected_ingredient_hallucinations': obj.get('suspected_ingredient_hallucinations', []),
            }
            out_rows.append(row)
            for d in DIMS:
                arm_scores[arm][d].append(obj[d])

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open('w', encoding='utf-8') as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    summary = {}
    for arm in ARMS:
        n = len(arm_scores[arm][DIMS[0]])
        assert n == 30, f'{arm} 应为 30 图，实际 {n}'
        summary[arm] = {d: round(sum(arm_scores[arm][d]) / n, 4) for d in DIMS}
    summary_payload = {
        'judge_model': 'Gemini 4 Hydrogen (Medium) 视觉子 Agent',
        'n_per_arm': 30,
        'note': '独立三臂盲评（53条去重还原至每臂30图），与原 DeepSeek V4.1 Flash 1017 四模型盲评不同裁判，口径分开对比',
        'arms': summary,
    }
    (RESULTS_DIR / 'scst_judge_summary.json').write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'已落盘 {len(out_rows)} 条记录至 {out_jsonl}，三臂均分:', json.dumps(summary_payload, ensure_ascii=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw-dir', type=Path, default=PACK_DIR / 'raw')
    ap.add_argument('--out', type=Path, default=RESULTS_DIR / 'scst_judge_scores.jsonl')
    args = ap.parse_args()
    main(args.raw_dir, args.out)
