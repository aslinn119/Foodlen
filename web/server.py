"""Local-only FoodLens HTTP service. No model weights or arbitrary local files are public routes."""
import argparse, csv, hashlib, io, json, os, subprocess, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
LOCK = threading.Lock()
LABELS = {
    'caption': {
        'v1': 'V1 原始CNN＋GRU',
        'v2': 'V2 词表修复版',
        'v3': 'V3 layer4 Transformer',
        'v4': 'V4 冻结ViT',
        'scst': 'V4 SCST 验证选点版',
    },
    'nutrition': {
        'a': 'A CNN＋GRU生成式',
        'b': 'B normalized CLIP＋LoRA',
    },
    'interval': {
        'clip': 'Omni 历史CLIP',
        'resnet18': 'Omni ResNet18',
        'mean': 'Omni 均值基线',
        'nutritionverse': 'NutritionVerse 餐盘适配',
    },
}

# Strict static & offline asset whitelist (no path concatenation from user input)
STATIC_WHITELIST = {
    '/': ('index.html', 'text/html; charset=utf-8'),
    '/app.css': ('app.css', 'text/css; charset=utf-8'),
    '/app.js': ('app.js', 'application/javascript; charset=utf-8'),
}


def build_asset_whitelist():
    assets = {}
    judge_dir = REPO / 'evaluation/task1_stage2/outputs/judge_four_model/deepseek_web_formal'
    for i in range(1, 31):
        sid = f'{i:02d}'
        assets[f'judge_{sid}'] = (judge_dir / sid / 'image.jpg', 'image/jpeg')
    attn_dir = REPO / 'evaluation/task1_stage2/attention_examples'
    for name in ('sample_0190', 'sample_1376', 'sample_4683'):
        assets[f'attn_{name}_heat'] = (attn_dir / name / 'attention.png', 'image/png')
    return assets


ASSET_WHITELIST = build_asset_whitelist()


def _read_json(rel_path):
    p = REPO / rel_path
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except Exception as exc:
        print(f'[WARN] Failed to read JSON {rel_path}: {exc}', file=sys.stderr, flush=True)
        return None


def _read_jsonl(rel_path):
    p = REPO / rel_path
    if not p.exists():
        return []
    try:
        return [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]
    except Exception as exc:
        print(f'[WARN] Failed to read JSONL {rel_path}: {exc}', file=sys.stderr, flush=True)
        return []


def _read_csv(rel_path):
    p = REPO / rel_path
    if not p.exists():
        return []
    try:
        with p.open('r', encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))
    except Exception as exc:
        print(f'[WARN] Failed to read CSV {rel_path}: {exc}', file=sys.stderr, flush=True)
        return []


def _translate_offline_caption(text, exact_map):
    if not text:
        return ''
    if text in exact_map:
        return exact_map[text]
    # Lightweight deterministic fallback for offline display only (never used in live mode)
    s = text.strip()
    repls = [
        ('a plate of ', '一盘'), ('a bowl of ', '一碗'), ('a pot of ', '一锅'),
        ('a glass bowl of ', '一玻璃碗'), ('a basket of ', '一篮'), ('a stack of ', '一叠'),
        ('a piece of ', '一块'), ('a few pieces of ', '几块'), ('a closeup of ', '特写：'),
        (' on a white plate', '，盛于白盘中'), (' on a round plate', '，盛于圆盘中'),
        (' on the side', '在旁'), (' on the top', '在顶部'), (' on top', '在顶部'),
        (' on the surface', '在表面'), (' with a spoon on the side', '，旁配勺子'),
        (' with a pair of chopsticks on the side', '，旁配筷子'),
        (' with ', '，配'), (' and ', '与'), (' topped with ', '，顶部撒有'),
        (' sprinkled with ', '，撒有'), (' garnished with ', '，点缀'),
        ('chopped green onions', '葱花'), ('chopped green onion', '葱花'),
        ('chopped spring onions', '葱花'), ('chopped spring onion', '葱花'),
        ('chopped parsley', '欧芹碎'), ('diced tomatoes', '番茄丁'),
        ('sliced mushrooms', '蘑菇片'), ('minced meat', '肉末'),
        ('golden crispy', '金黄酥脆的'), ('golden brown', '金黄棕色的'),
        ('crispy crust', '酥脆外皮'), ('white rice', '白米饭'),
        ('rice noodles', '米粉'), ('<UNK>', '[未知词]'),
    ]
    for k, v in repls:
        s = s.replace(k, v)
    return s


def build_offline_cases():
    zh_cfg = _read_json('web/offline_zh.json') or {}
    cats_zh = zh_cfg.get('categories_zh', {})
    caps_zh = zh_cfg.get('exact_captions_zh', {})

    judge_rows = _read_jsonl('evaluation/task1_stage2/outputs/judge_four_model/deepseek_web_formal/results/judge_scores.jsonl')
    blind_key = _read_json('evaluation/task1_stage2/outputs/judge_four_model/blind_key.json') or {}
    key_map = {r['candidate_id']: r for r in blind_key.get('rows', [])}

    task2_rows = _read_jsonl('evaluation/task1_stage2/task2_same_image/task2_model_b_same_images.jsonl')
    task2_map = {r['file_name']: r.get('nutrition') for r in task2_rows if 'file_name' in r}

    scst_orig = {r['image_id']: r['caption'] for r in _read_jsonl('experiments/scst/results/ce_original_test_predictions.jsonl')}
    scst_cont = {r['image_id']: r['caption'] for r in _read_jsonl('experiments/scst/results/ce_continued_test_predictions.jsonl')}
    scst_rl = {r['image_id']: r['caption'] for r in _read_jsonl('experiments/scst/results/scst_test_predictions.jsonl')}
    scst_judge_rows = _read_jsonl('experiments/scst/results/scst_judge_scores.jsonl')
    scst_judge_map = {}
    for jr in scst_judge_rows:
        if jr.get('model') == 'scst' and jr.get('image_id'):
            scst_judge_map[jr['image_id']] = {
                'visual_consistency': jr.get('visual_consistency'),
                'food_identification': jr.get('food_identification'),
                'detail_accuracy': jr.get('detail_accuracy'),
                'language_quality': jr.get('language_quality'),
            }

    by_img = {}
    for r in judge_rows:
        cid = r['candidate_id']
        sid = r['image_id']
        meta = key_map.get(cid, {})
        fn = meta.get('image_id', '')
        cat = fn.split('/')[1] if '/' in fn else f'Sample {sid}'
        cat_clean = cat.replace('_', ' ')
        entry = by_img.setdefault(sid, {
            'id': f'judge_{sid}',
            'sample_id': sid,
            'file_name': fn,
            'category': cat_clean,
            'category_zh': cats_zh.get(cat_clean, ''),
            'asset_id': f'judge_{sid}',
            'reference': r.get('reference', ''),
            'captions': [],
            'nutrition': task2_map.get(fn),
            'scst': {
                'ce_original': scst_orig.get(fn, ''),
                'ce_continued': scst_cont.get(fn, ''),
                'scst': scst_rl.get(fn, ''),
                'scst_zh': _translate_offline_caption(scst_rl.get(fn, ''), caps_zh),
                'judge_scores': scst_judge_map.get(fn),
            } if fn in scst_rl else None,
        })
        cand_txt = r.get('candidate', '')
        entry['captions'].append({
            'candidate_id': cid,
            'model': meta.get('model', '未知模型'),
            'text': cand_txt,
            'text_zh': _translate_offline_caption(cand_txt, caps_zh),
            'scores': {
                'visual_consistency': r.get('visual_consistency'),
                'food_identification': r.get('food_identification'),
                'detail_accuracy': r.get('detail_accuracy'),
                'language_quality': r.get('language_quality'),
            },
            'reasons': r.get('reasons', {}),
        })

    judge_cases = [by_img[k] for k in sorted(by_img.keys())]

    attn_cases = []
    for name in ('sample_0190', 'sample_1376', 'sample_4683'):
        cj = _read_json(f'evaluation/task1_stage2/attention_examples/{name}/caption.json')
        if cj:
            acat = str(cj.get('category', name)).replace('_', ' ')
            acapt = cj.get('caption', '')
            attn_cases.append({
                'id': f'attn_{name}',
                'sample_name': name,
                'category': acat,
                'category_zh': cats_zh.get(acat, ''),
                'caption': acapt,
                'caption_zh': _translate_offline_caption(acapt, caps_zh),
                'reference': cj.get('reference', ''),
                'tokens': cj.get('tokens', []),
                'coordinates': cj.get('coordinates', ''),
                'asset_id': f'attn_{name}_heat',
            })

    reranked = _read_jsonl('experiments/reranking/results/reranked.jsonl')
    pool_rows = _read_jsonl('experiments/reranking/results/pool_study.jsonl')
    pool_map = {r['image_id']: r for r in pool_rows if 'image_id' in r}
    rerank_cases = []
    for r in reranked[100:]:
        fn = r.get('file_name', '')
        cands = r.get('candidates', [])
        beam_txt = cands[0].get('caption', '') if cands else ''
        ps = pool_map.get(fn)
        if ps or r.get('caption') != r.get('greedy'):
            rerank_cases.append({
                'id': f'rerank_{r.get("image_id", len(rerank_cases))}',
                'file_name': fn,
                'category': fn.split('/')[1].replace('_', ' ') if '/' in fn else 'Rerank',
                'reference': r.get('reference', ''),
                'greedy': r.get('greedy', ''),
                'beam': beam_txt,
                'beam_clip': r.get('caption', ''),
                'candidates': [
                    {
                        'caption': c.get('caption', ''),
                        'generation_score': round(float(c.get('generation_score', 0.0)), 4),
                        'clip_cosine': round(float(c.get('clip_cosine', 0.0)), 4),
                    }
                    for c in cands[:4]
                ],
                'local_evidence': {
                    'pool': ps.get('pool', []),
                    'global_scores': [round(float(x), 4) for x in ps.get('global_scores', [])],
                    'local_scores': [round(float(x), 4) for x in ps.get('local_scores', [])],
                    'chosen': ps.get('chosen', {}),
                } if ps else None,
            })
            if len(rerank_cases) >= 24:
                break

    return {
        'judge_cases': judge_cases,
        'attention_cases': attn_cases,
        'rerank_cases': rerank_cases,
    }


def build_offline_experiments():
    scst_judge_rows = _read_jsonl('experiments/scst/results/scst_judge_scores.jsonl')
    scst_judge_summary = None
    if scst_judge_rows:
        dims = ['visual_consistency', 'food_identification', 'detail_accuracy', 'language_quality']
        by_arm = {}
        for r in scst_judge_rows:
            m = r.get('model')
            if m:
                by_arm.setdefault(m, []).append(r)
        scst_judge_summary = {
            arm: {d: round(sum(int(x[d]) for x in rows if x.get(d) is not None) / len(rows), 4) for d in dims}
            for arm, rows in by_arm.items() if rows
        }
    return {
        'task1_four_model': _read_csv('evaluation/task1_stage2/outputs/v1_v4_test/v1_v2_reevaluation.csv'),
        'task1_v2_repaired': _read_csv('task1/v2_vocab_repaired/comparison.csv'),
        'scst_comparison': _read_csv('experiments/scst/results/comparison.csv'),
        'scst_entity': _read_json('experiments/scst/results/entity_metrics.json'),
        'scst_judge_summary': scst_judge_summary,
        'task2_summary': _read_json('task2/nutrition/results_repaired_20261123/summary.json'),
        'challenge_omni': _read_json('experiments/nutrition_challenge/challenge_external/results/metrics.json'),
        'challenge_coverage': _read_json('experiments/nutrition_challenge/challenge_external/results/coverage_summary.json'),
        'challenge_nv': _read_json('experiments/nutrition_challenge/challenge_external/nutritionverse_extension/metrics.json'),
        'judge_means': _read_csv('evaluation/task1_stage2/outputs/judge_four_model/正式盲评_四模型均分.csv'),
        'rerank_coco': _read_json('experiments/reranking/results/coco_metrics.json'),
        'rerank_entity': _read_json('experiments/reranking/results/entity_metrics_human.json'),
        'rerank_pool': _read_json('experiments/reranking/results/pool_summary.json'),
    }


def load_config(path):
    c = json.loads(path.read_text(encoding='utf-8-sig'))

    def expand(v):
        if isinstance(v, str):
            return str((REPO / v).resolve()) if not Path(v).is_absolute() else v
        if isinstance(v, list):
            return [expand(x) for x in v]
        if isinstance(v, dict):
            return {k: expand(x) for k, x in v.items()}
        return v

    return expand(c)


def required(c, task, model):
    if task == 'caption':
        s = c.get('captions', {}).get(model, {})
        if not s:
            return [Path('__not_configured__')]
        return [Path(s['source']), Path(s['checkpoint'])] + ([Path(s['backbone'])] if model in ['v4', 'scst'] else [])
    root = Path(c.get('task2_root' if task == 'nutrition' else 'challenge_root', '__not_configured__'))
    if task == 'nutrition':
        return [
            root / 'predict.py',
            root / ('checkpoints_caption' if model == 'a' else 'checkpoints_lora_mt_normalized') / 'best_model.pt',
            *([root / 'clip_model/config.json', root / 'ingredients.json'] if model == 'b' else []),
        ]
    return [
        root / 'checkpoints/best_model.pt',
        root / 'checkpoints_lora_mt/best_model.pt',
        root / 'clip_model/pytorch_model.bin',
        root / 'challenge_external/results/calibration.json',
    ] + ([root / 'challenge_external/nutritionverse_extension/head.npz'] if model == 'nutritionverse' else [])


def catalog(c):
    return {
        t: [
            {
                'id': m,
                'label': label,
                'ready': all(p.exists() for p in required(c, t, m)),
                'reason': '资源就绪' if all(p.exists() for p in required(c, t, m)) else '尚未配置完整模型资源',
            }
            for m, label in models.items()
        ]
        for t, models in LABELS.items()
    }


class Handler(BaseHTTPRequestHandler):
    def respond(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def send_bytes(self, code, data, ctype):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parts = urlsplit(self.path)
        path = parts.path
        if path in STATIC_WHITELIST:
            fname, ctype = STATIC_WHITELIST[path]
            fp = ROOT / fname
            if not fp.exists():
                return self.respond(404, {'error': '静态资源不存在'})
            return self.send_bytes(200, fp.read_bytes(), ctype)
        if path == '/api/models':
            return self.respond(200, catalog(self.server.cfg))
        if path == '/api/offline/cases':
            return self.respond(200, build_offline_cases())
        if path == '/api/offline/experiments':
            return self.respond(200, build_offline_experiments())
        if path == '/api/offline/asset':
            aid = parse_qs(parts.query).get('id', [''])[0]
            if aid not in ASSET_WHITELIST:
                return self.respond(404, {'error': '未在白名单中的离线资源'})
            fp, ctype = ASSET_WHITELIST[aid]
            if not fp.exists():
                return self.respond(404, {'error': '离线资源文件缺失'})
            return self.send_bytes(200, fp.read_bytes(), ctype)
        if path == '/sample.png':
            sample = REPO / 'task2/nutrition/demo_images/dish_1556575327.png'
            if not sample.exists():
                return self.respond(404, {'error': '示例图片未随当前副本提供，请上传自己的图片'})
            return self.send_bytes(200, sample.read_bytes(), 'image/png')
        return self.respond(404, {'error': '未找到该资源'})

    def do_POST(self):
        parts = urlsplit(self.path)
        if parts.path != '/api/predict':
            return self.respond(404, {'error': '未找到该接口'})
        origin = self.headers.get('Origin')
        if origin and origin not in [f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}']:
            return self.respond(403, {'error': '来源不受支持'})
        try:
            q = parse_qs(parts.query)
            task = q.get('task', [''])[0]
            model = q.get('model', [''])[0]
            device = q.get('device', ['auto'])[0]
            if task not in LABELS or model not in LABELS[task] or device not in ['auto', 'cpu', 'cuda']:
                return self.respond(400, {'error': '任务、模型或设备不受支持'})
            size = int(self.headers.get('Content-Length', '0'))
            if size <= 0 or size > 12 * 1024 * 1024:
                return self.respond(413, {'error': '请选择不超过12 MB的图片'})
            if not all(p.exists() for p in required(self.server.cfg, task, model)):
                return self.respond(503, {'error': '模型资源不完整，请按web/README.md配置权重'})
            if not LOCK.acquire(blocking=False):
                return self.respond(429, {'error': '已有任务正在推理，请稍后重试'})
            try:
                data = self.rfile.read(size)
                with Image.open(io.BytesIO(data)) as im:
                    if im.width * im.height > 20_000_000:
                        raise ValueError('图片像素过大，请缩小到2000万像素以内')
                    im.verify()
                with tempfile.TemporaryDirectory(prefix='request-', dir=self.server.work) as directory:
                    path = Path(directory) / 'input.image'
                    path.write_bytes(data)
                    request = {'config': self.server.cfg, 'image': str(path), 'task': task, 'model': model, 'device': device}
                    env = os.environ.copy()
                    env.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
                    torch_home = self.server.cfg.get('torch_home')
                    if torch_home:
                        env.setdefault('TORCH_HOME', str(torch_home))
                    start = time.perf_counter()
                    result = subprocess.run(
                        [self.server.cfg.get('python', sys.executable), '-X', 'utf8', str(ROOT / 'worker.py')],
                        input=json.dumps(request),
                        text=True,
                        encoding='utf-8',
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        env=env,
                        timeout=180,
                    )
                    if result.returncode:
                        print(result.stderr, file=sys.stderr, flush=True)
                        raise RuntimeError('模型运行失败。请核对环境、权重和设备；详细原因见启动终端。')
                    output = json.loads(result.stdout)
                    output.update(
                        elapsed_seconds=round(time.perf_counter() - start, 3),
                        image_sha256=hashlib.sha256(data).hexdigest(),
                        filename=q.get('name', ['uploaded image'])[0],
                        source='live_inference',
                    )
            finally:
                LOCK.release()
            return self.respond(200, output)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            return self.respond(400, {'error': '图片无效、损坏或尺寸过大，请重新选择普通RGB图片'})
        except subprocess.TimeoutExpired:
            return self.respond(504, {'error': '推理超过180秒，请检查设备或改用更小模型'})
        except RuntimeError as error:
            return self.respond(500, {'error': str(error)})

    def log_message(self, fmt, *args):
        print(fmt % args, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, default=ROOT / 'config.local.json')
    p.add_argument('--port', type=int, default=8765)
    a = p.parse_args()
    cfg = load_config(a.config if a.config.exists() else ROOT / 'config.example.json')
    s = ThreadingHTTPServer(('127.0.0.1', a.port), Handler)
    s.cfg = cfg
    s.work = ROOT / '.runtime'
    s.work.mkdir(exist_ok=True)
    print(f'FoodLens http://127.0.0.1:{a.port}', flush=True)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        s.server_close()


if __name__ == '__main__':
    main()
