"""Score all three B variants with the repository vocabulary and fixed denominator."""
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from metrics import NUM_KEYS, ingredient_f1, nutrition_to_text, tokenize
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def names(objects):
    return [{item["name"] for item in obj["items"]} for obj in objects]


def fixed_scores(pred, truth, labels):
    if len(labels) != 151 or len(set(labels)) != 151:
        raise ValueError("Expected 151 unique labels from task2/nutrition/ingredients.json")
    result = ingredient_f1(pred, truth, labels=labels)
    # Independent cross-check. Absent and completely missed labels both count as zero.
    per_label = []
    for label in labels:
        hits = sum(label in a and label in b for a, b in zip(pred, truth, strict=True))
        count = sum(label in a for a in pred) + sum(label in b for b in truth)
        per_label.append(2 * hits / count if count else 0.0)
    np.testing.assert_allclose(result["macro_f1"], sum(per_label) / 151, rtol=0, atol=1e-12)
    result["zero_f1_classes"] = per_label.count(0.0)
    tp = sum(len(a & b) for a, b in zip(pred, truth, strict=True))
    fp = sum(map(len, pred)) - tp
    fn = sum(map(len, truth)) - tp
    np.testing.assert_allclose(result["micro_f1"], 2*tp/max(1, 2*tp+fp+fn))
    result.update(tp=tp, fp=fp, fn=fn)
    return result


def score(split):
    labels = json.loads((ROOT / "ingredients.json").read_bytes())
    refs = read(ROOT / "annotations" / f"{split}.jsonl")
    ids = [r["dish_id"] for r in refs]
    truth = [r["target"] for r in refs]
    true_names = names(truth)
    gt = {i: [" ".join(tokenize(r["target_text"]))] for i, r in enumerate(refs)}
    paths = {
        "v3": ROOT / "final_results_v3_20261119" / f"b_{split}_predictions.jsonl",
        "previous": ROOT / "ingredient_spatial" / f"{split}_predictions.jsonl",
        "new": HERE / f"{split}_predictions.jsonl",
    }
    report = {}
    for model, path in paths.items():
        data = read(path)
        lookup = {r["dish_id"]: r["parsed"] for r in data}
        if len(data) != len(lookup) or len(set(ids)) != len(ids) or set(lookup) != set(ids):
            raise ValueError(f"Duplicate or unmatched dish IDs in {path}")
        objects = [lookup[key] for key in ids]
        if model == "v3":
            baseline = objects
        pred = names(objects)
        result = fixed_scores(pred, true_names, labels)
        if model == "v3":
            official = ROOT / "results_repaired_20261123" / f"b_{split}_metrics.json"
            saved = json.loads(official.read_bytes())
            for key in ("macro_f1","micro_f1","micro_p","micro_r","macro_class_count"):
                np.testing.assert_allclose(result[key], saved[key], atol=1e-12, rtol=0)
        hyp = {i: [" ".join(tokenize(nutrition_to_text(p)))] for i,p in enumerate(objects)}
        with contextlib.redirect_stdout(io.StringIO()):
            bleu, _ = Bleu(4).compute_score(gt, hyp)
            rouge, _ = Rouge().compute_score(gt, hyp)
            cider, _ = Cider().compute_score(gt, hyp)
        result.update(bleu_4=bleu[3],rouge_l=rouge,cider_d=cider,images=len(ids))
        result["mse"] = {k:float(np.mean([(a[k]-b[k])**2 for a,b in zip(objects,truth)])) for k in NUM_KEYS}
        result["numeric_changed"] = sum(any(a[k]!=b[k] for k in NUM_KEYS) for a,b in zip(objects,baseline))
        if result["numeric_changed"]:
            raise ValueError(f"Five nutrition outputs must match normalized B in {path}")
        for obj, items in zip(objects, pred, strict=True):
            values = [obj[k] for k in NUM_KEYS] + [item["weight_g"] for item in obj["items"]]
            if not np.isfinite(values).all() or min(values) < 0:
                raise ValueError(f"Invalid nutrition or ingredient weight in {path}")
            if not 1 <= len(items) == len(obj["items"]) <= 16:
                raise ValueError("Empty, duplicate or oversized ingredient list")
            if abs(sum(item["weight_g"] for item in obj["items"])-obj["total_weight_g"]) > .001:
                raise ValueError("Weight reconciliation failed")
        report[model] = result
        print(split,model, result["images"], result["micro_f1"], result["macro_f1"],result["zero_f1_classes"])
    return report


if __name__ == "__main__":
    for split in ("val","test"):
        metrics=score(split)
        path=HERE/f"{split}_comparison.json"
        if path.exists():
            saved=json.loads(path.read_bytes())
            for key,row in metrics.items():
                for name,value in row.items():
                    if isinstance(value,float):
                        np.testing.assert_allclose(value,saved[key][name],rtol=0,atol=1e-10)
                    elif value!=saved[key][name]:
                        raise ValueError(f"Mismatch in {split}/{key}/{name}")
        else:
            path.write_text(json.dumps(metrics,indent=2,allow_nan=False),encoding="utf8")
