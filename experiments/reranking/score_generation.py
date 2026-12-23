"""Teacher-forced V4 scores for all nine slots, using the original decoding mask."""
import argparse
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from common import ROOT, load, read, lines, tensor


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('dataset', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = 'cpu'
    model, state = load(args.checkpoint, device)
    config, vocab = state['config'], state['vocab']
    pad, bos, eos = (config[k] for k in ('pad_id', 'bos_id', 'eos_id'))
    directory = ROOT/'results'
    refs = {r['file_name']: r['caption'] for r in read(args.dataset/'annotations/val.jsonl')}
    original = {r['image_id']: r for r in read(directory/'clip_candidates.jsonl')}
    output = []
    errors = []
    for row in read(directory/'extension.jsonl') + read(directory/'pool_study.jsonl'):
        image = row['image_id']
        memory = model.encode_image(tensor({'file_name': image}, args.dataset, device))
        sequences = []
        for caption in row['pool']:
            ids = [bos] + [vocab[word] for word in caption.split()]
            if len(ids) < config['max_len']:
                ids.append(eos)
            sequences.append(torch.tensor(ids))
        tokens = pad_sequence(sequences, batch_first=True, padding_value=pad).to(device)
        logits = model.decode(memory.expand(len(sequences), -1, -1), tokens[:, :-1])
        logits[:, :, [pad, bos]] = -torch.inf
        target = tokens[:, 1:]
        logp = logits.log_softmax(-1).gather(2, target.unsqueeze(-1)).squeeze(-1)
        mask = target.ne(pad)
        scores = (logp.masked_fill(~mask, 0).sum(1) / mask.sum(1)).tolist()
        if image in original:
            prev = original[image]
            expected = [c['generation_score'] for c in prev['candidates']] + [prev['greedy_score']]
            errors.extend(abs(a-b) for a, b in zip(scores[:5], expected, strict=True))
            if max(errors[-5:]) > 1e-4:
                print(image, errors[-5:], flush=True)
        output.append(dict(image_id=image, reference=refs[image], generation=scores))
    print('Compared', len(errors), 'previous scores, max deviation', max(errors))
    if len(errors) != 1000 or max(errors) > 1e-4:
        raise ValueError('Generation scores do not match original inference')
    lines(directory/'generation_scores.jsonl', output)


if __name__ == '__main__':
    main()
