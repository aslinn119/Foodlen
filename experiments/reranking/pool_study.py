"""Frozen candidate-pool ablation. Run alongside common.py."""
import argparse
import hashlib
import random
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from common import ROOT, beams, distribution, greedy, lines, load, read, tensor, text
from entities import extract

SEED = 20261203


def diverse(mem, model, config, vocab, seed):
    generator = torch.Generator(device='cpu').manual_seed(seed)
    ids = torch.full((4, 1), config['bos_id'], device=mem.device)
    ended = torch.zeros(4, dtype=torch.bool, device=mem.device)
    for _ in range(config['max_len'] - 1):
        scores, idx = distribution(model, mem.expand(4, -1, -1), ids, config).topk(5)
        draw = torch.multinomial(scores.cpu().softmax(-1), 1, generator=generator)
        token = idx.gather(1, draw.to(ids.device))
        ids = torch.cat([ids, token], dim=1)
        ended |= token[:, 0] == config['eos_id']
        if ended.all():
            break
    return [text(seq, vocab) for seq in ids.tolist()]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('assets', type=Path, help='Original Innovation1 model package')
    parser.add_argument('dataset', type=Path, help='Food500Cap_ready')
    parser.add_argument('out', type=Path)
    parser.add_argument('--extension', action='store_true',
                        help='Generate tuning pools and a separate 300-image validation sample')
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, state = load(args.assets/'weights/v4_full.pt', device)
    config, vocab = state['config'], state['vocab']
    directory = args.assets/'weights/clip'
    clip = CLIPModel.from_pretrained(directory).to(device).eval()
    processor = CLIPProcessor.from_pretrained(directory)
    previous = read(ROOT/'results/clip_candidates.jsonl')
    used = {r['image_id'] for r in previous}
    rest = sorted(r['file_name'] for r in read(args.dataset/'annotations/val.jsonl')
                  if r['file_name'] not in used)
    fresh = random.Random(SEED).sample(rest, 40)
    old = {r['image_id']: r for r in previous[100:]}
    if args.extension:
        old = {r['image_id']: r for r in previous[:100]}
        remaining = sorted(set(rest) - set(fresh))
        fresh = random.Random(SEED + 1).sample(remaining, 300)
    results = []
    for image_id in [*old, *fresh]:
        mem = model.encode_image(tensor({'file_name': image_id}, args.dataset, device))
        if image_id in old:
            base = [c['caption'] for c in old[image_id]['candidates']]
            greedy_caption = old[image_id]['greedy']
        else:
            base = [text(seq, vocab) for seq, _ in beams(model, mem, config)]
            greedy_caption = text(greedy(model, mem, config)[0], vocab)
        seed = int(hashlib.sha256(image_id.encode()).hexdigest()[:8], 16) + SEED
        pool = base + [greedy_caption] + diverse(mem, model, config, vocab, seed)
        # Four overlapping corner crops, each two thirds of the full image dimensions.
        with Image.open(args.dataset/image_id) as source:
            im = source.convert('RGB')
        w, h = im.size
        crops = [im.crop((x, y, x+2*w//3, y+2*h//3))
                 for x in [0, w-2*w//3] for y in [0, h-2*h//3]]
        entities = sorted({e for caption in pool for e in extract(caption)})
        prompts = ['a photo of ' + e.replace('_', ' ') for e in entities]
        inputs = processor(images=[im, *crops], text=pool+prompts,
                           return_tensors='pt', padding=True, truncation=True).to(device)
        out = clip(**inputs)
        cosine = (out.image_embeds @ out.text_embeds.T).cpu()
        global_scores = cosine[0, :len(pool)].tolist()
        patch = dict(zip(entities, cosine[1:, len(pool):].amax(dim=0).tolist()))
        # Use mean strongest crop match; neutral fallback for captions without entities.
        local = [sum(patch[e] for e in extract(c))/len(extract(c)) if extract(c)
                 else global_scores[i] for i, c in enumerate(pool)]
        mixed = [(g+l)/2 for g, l in zip(global_scores, local)]
        methods = {'beam_clip': max(range(4), key=global_scores.__getitem__),
                   'plus_greedy': max(range(5), key=global_scores.__getitem__),
                   'expanded_clip': max(range(9), key=global_scores.__getitem__),
                   'beam_local': max(range(4), key=mixed.__getitem__),
                   'expanded_local': max(range(9), key=mixed.__getitem__)}
        split = 'historical' if image_id in old else 'fresh'
        if args.extension:
            split = 'tune' if image_id in old else 'validation'
        results.append(dict(image_id=image_id, split=split,
                            pool=pool, global_scores=global_scores, local_scores=local, chosen=methods))
    lines(args.out, results)


if __name__ == '__main__':
    main()
