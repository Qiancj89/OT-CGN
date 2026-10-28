"""Evaluate frozen revision checkpoints without overwriting training artifacts."""

import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[1]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

ROOT = CODE_ROOT
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_ROOT / 'exp_ablation'))
import ablation_models as models
from inference_ablation import TruePatientLevelDataset, calculate_classification_metrics

VARIANTS = ['Full', 'No_OT', 'No_GCN', 'No_Ortho', 'MLP_Control']
SEEDS = [11, 29, 47]
CONCEPTS = ['Internal_Echo', 'Morphology', 'Boundary', 'Solid', 'Separation', 'Nipple', 'Blood_Flow']
OUT = HERE / 'multiseed_evaluation'
TRAIN_CSV = DATA_ROOT / 'advanced_clinical_data.csv'
TEST_CSV = DATA_ROOT / 'advanced_test_clinical_data.csv'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def seg_metrics(pred, gt):
    p, g = pred > .5, gt > .5
    inter, union = (p & g).sum(), (p | g).sum()
    ps, gs = p.sum(), g.sum()
    iou = inter / union if union else 1.
    # Exact all-foreground Hausdorff distance, equivalent to the legacy code.
    hd = max(distance_transform_edt(~g)[p].max(), distance_transform_edt(~p)[g].max()) if ps and gs else 362.
    return dict(DSC=2 * inter / (ps + gs) if ps + gs else 1., IoU=iou,
                HD=float(hd), VOE=100 * (1 - iou), RVD=100 * (ps - float(gs)) / gs if gs else 0., PA=(p == g).mean())


def log_audit(path):
    text = path.read_text(encoding='utf-8')
    epochs = re.findall(r'Epoch (\d+) - Loss [\d.]+ \| DSC: ([\d.]+) \| AUC: ([\d.]+)', text)
    best = max(epochs, key=lambda e: float(e[1]) + float(e[2]))
    return {'last_logged_epoch': max(int(e[0]) for e in epochs),
            'best_epoch_from_rounded_log': int(best[0]), 'selection': 'maximum validation (AUC + DSC) / 2',
            'note': 'Rounded logs cannot uniquely identify tied checkpoint epochs.'}


def evaluate(args):
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    test_df = pd.read_csv(TEST_CSV)
    assert test_df.Internal_Echo.value_counts().to_dict() == {0: 23, 1: 17, 2: 4, 3: 23}
    assert test_df.English_Name.is_unique
    ds = TruePatientLevelDataset(str(DATA_ROOT / 'PreprocessedTestData'), str(TEST_CSV), str(TRAIN_CSV))
    assert len(ds) == 266 and len({s['patient'] for s in ds.samples}) == 67
    for s in ds.samples:
        for f in [s['pc_f'], *s['bag_fs']]:
            assert (Path(s['p_orig']) / f).is_file()
        assert (Path(s['p_mask']) / (Path(s['mask_f']).stem + '.png')).is_file(), 'Missing reference mask'
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    shared = {'test_csv_sha256': sha(TEST_CSV), 'train_csv_sha256': sha(TRAIN_CSV),
              'model_code_sha256': sha(Path(models.__file__)), 'evaluator_sha256': sha(Path(__file__)),
              'image_manifest_sha256': hashlib.sha256(json.dumps([
                  (s['patient'], s['pc_f'], s['pb_f'], s['mask_f'], s['bag_fs']) for s in ds.samples]).encode()).hexdigest(),
              'torch': torch.__version__, 'precision': 'FP32', 'batch_size': args.batch_size,
              'records': 67, 'images': 266, 'negative': 56, 'positive': 11,
              'echo_mapping': '0->0, 1->1, original 3->2, original 4->3',
              'dataset_protocol': 'Unmodified legacy image-wise loader; mean image probabilities per exact record identifier.'}
    for variant in args.variants:
        for seed in args.seeds:
            name = f'{variant}_seed{seed}'
            src = HERE / 'multiseed_results' / name
            ckpt = src / 'best_combined_model.pth'
            dest = OUT / name
            dest.mkdir(parents=True, exist_ok=True)
            manifest = dict(shared, variant=variant, seed=seed, checkpoint_sha256=sha(ckpt), **log_audit(src / 'train.log'))
            done = dest / 'completed.json'
            if done.exists() and json.loads(done.read_text())['manifest'] == manifest:
                print(f'SKIP verified completed {name}', flush=True)
                continue
            start = time.time()
            print(f'START {name}: logged through epoch {manifest["last_logged_epoch"]}', flush=True)
            constructor = models.convnext_tiny
            with patch.object(models, 'convnext_tiny', side_effect=lambda **kw: constructor(weights=None)):
                model = getattr(models, 'Model_' + variant)()
            state = torch.load(ckpt, map_location='cpu', weights_only=True)
            model.load_state_dict(state, strict=True)
            del state
            model = model.cuda().eval()
            params = sum(p.numel() for p in model.parameters())
            captured = {}
            def hook(module, inputs, outputs):
                c = F.normalize(torch.stack(outputs, dim=1), dim=-1)
                gram = torch.bmm(c, c.transpose(1, 2))
                mask = ~torch.eye(7, dtype=torch.bool, device=c.device)
                captured['cosine'] = gram[:, mask].abs().mean(1).detach().cpu().numpy()
            handle = model.concept_gen.register_forward_hook(hook) if hasattr(model, 'concept_gen') and model.concept_gen is not None else None
            rows = []
            with torch.inference_mode():
                for batch in loader:
                    output = model(*(batch[k].cuda() for k in ['pb', 'pc', 'ubs', 'uv', 'bm']))
                    probs = output[4].sigmoid().cpu().numpy().ravel()
                    masks = output[0].sigmoid().cpu().numpy()[:, 0]
                    cp = [x.softmax(1).cpu().numpy() for x in output[3]] if output[3] is not None else None
                    for i, record in enumerate(batch['patient']):
                        row = dict(Record=record, Image=batch['pc_f'][i], GT=int(batch['mal'][i].item()), Prob=float(probs[i]))
                        row.update(seg_metrics(masks[i], batch['mask_gt'][i, 0].numpy()))
                        if cp is not None:
                            row['MeanAbsConceptCosine'] = float(captured['cosine'][i])
                            for j, concept in enumerate(CONCEPTS):
                                row[concept + '_GT'] = int(batch['clin'][i, j].item())
                                row[concept + '_Pred'] = int(cp[j][i].argmax())
                                for k, value in enumerate(cp[j][i]):
                                    row[f'{concept}_Prob{k}'] = float(value)
                        rows.append(row)
                    if len(rows) % 40 < args.batch_size:
                        print(f'  {name}: {len(rows)}/266 images, {time.time()-start:.0f}s', flush=True)
            df = pd.DataFrame(rows)
            assert np.isfinite(df.select_dtypes('number').values).all()
            df.to_csv(dest / 'image_predictions.csv', index=False)
            records = df.groupby('Record', sort=True).agg(GT=('GT', 'first'), Prob=('Prob', 'mean'), DSC=('DSC', 'mean'))
            records.to_csv(dest / 'record_predictions.csv')
            m = calculate_classification_metrics(records.GT, records.Prob)
            m['AP'] = average_precision_score(records.GT, records.Prob)
            m['Specificity'] = ((records.Prob <= .5) & (records.GT == 0)).sum() / (records.GT == 0).sum()
            m.update({key: df[key].mean() for key in ['DSC', 'IoU', 'HD', 'VOE', 'RVD', 'PA']})
            m['RecordMeanDSC'] = records.DSC.mean()
            if cp is not None:
                cm = []
                for concept in CONCEPTS:
                    gt, pred = df[concept + '_GT'], df[concept + '_Pred']
                    cm.append(dict(Concept=concept, Accuracy=accuracy_score(gt, pred),
                                   MacroF1=f1_score(gt, pred, average='macro', zero_division=0),
                                   WeightedF1=f1_score(gt, pred, average='weighted', zero_division=0)))
                pd.DataFrame(cm).to_csv(dest / 'concept_metrics.csv', index=False)
                m['ConceptAccuracy'] = np.mean([x['Accuracy'] for x in cm])
                m['ConceptWeightedF1'] = np.mean([x['WeightedF1'] for x in cm])
                m['MeanAbsConceptCosine'] = df.MeanAbsConceptCosine.mean()
            result = {'manifest': manifest, 'parameters': params, 'seconds': time.time() - start, 'metrics': m}
            done.write_text(json.dumps(result, indent=2), encoding='utf-8')
            print(f'DONE {name}: AUC={m["AUC"]:.4f}, DSC={m["DSC"]:.4f}, {time.time()-start:.0f}s', flush=True)
            if handle:
                handle.remove()
            del model
            torch.cuda.empty_cache()


def auc_batch(y, scores):
    pos, neg = scores[..., y == 1], scores[..., y == 0]
    return ((pos[..., :, None] > neg[..., None, :]) + .5 * (pos[..., :, None] == neg[..., None, :])).mean(axis=(-2, -1))


def aggregate():
    rows, predictions = [], {}
    for variant in VARIANTS:
        predictions[variant] = []
        for seed in SEEDS:
            dest = OUT / f'{variant}_seed{seed}'
            d = json.loads((dest / 'completed.json').read_text())
            rows.append(dict(Variant=variant, Seed=seed, Parameters=d['parameters'], LastLoggedEpoch=d['manifest']['last_logged_epoch'], **d['metrics']))
            predictions[variant].append(pd.read_csv(dest / 'record_predictions.csv').set_index('Record'))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'per_seed_metrics.csv', index=False)
    metrics = [c for c in df.select_dtypes('number') if c not in ['Seed', 'LastLoggedEpoch']]
    summary = {v: {k: {'mean': float(df.loc[df.Variant == v, k].mean()), 'sd': float(df.loc[df.Variant == v, k].std(ddof=1))}
                   for k in metrics if df.loc[df.Variant == v, k].notna().any()} for v in VARIANTS}
    ref = predictions['Full'][0]
    y = ref.GT.to_numpy().astype(int)
    for values in predictions.values():
        for p in values:
            assert p.index.equals(ref.index) and np.array_equal(p.GT, y)
    scores = {v: np.stack([p.Prob for p in ps]) for v, ps in predictions.items()}
    dscores = {v: np.stack([p.DSC for p in ps]) for v, ps in predictions.items()}
    rng = np.random.default_rng(20260912)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    indices = np.concatenate([rng.choice(neg, (5000, len(neg))), rng.choice(pos, (5000, len(pos)))], axis=1)
    by = np.r_[np.zeros(len(neg), int), np.ones(len(pos), int)]
    comparisons = []
    for variant in VARIANTS[1:]:
        a, b = scores['Full'], scores[variant]
        boot = (auc_batch(by, a[:, indices]) - auc_batch(by, b[:, indices])).mean(axis=0)
        diff = float((auc_batch(y, a) - auc_batch(y, b)).mean())
        # Exchange model outputs within a record, jointly across seeds.
        swap = rng.integers(0, 2, (5000, len(y)), dtype=bool)[None, :, :]
        pa, pb = np.where(swap, b[:, None, :], a[:, None, :]), np.where(swap, a[:, None, :], b[:, None, :])
        perm = (auc_batch(y, pa) - auc_batch(y, pb)).mean(axis=0)
        pvalue = (1 + (np.abs(perm) >= abs(diff) - 1e-12).sum()) / 5001
        dsc_boot = (dscores['Full'][:, indices] - dscores[variant][:, indices]).mean(axis=(0, 2))
        comparisons.append(dict(Comparison='Full - ' + variant, AUC_difference=diff,
                                AUC_CI_low=float(np.quantile(boot, .025)), AUC_CI_high=float(np.quantile(boot, .975)),
                                AUC_permutation_p=float(pvalue),
                                RecordMeanDSC_difference=float((dscores['Full'] - dscores[variant]).mean()),
                                DSC_CI_low=float(np.quantile(dsc_boot, .025)), DSC_CI_high=float(np.quantile(dsc_boot, .975))))
    order = np.argsort([c['AUC_permutation_p'] for c in comparisons])
    adjusted = 0.
    for rank, index in enumerate(order):
        adjusted = max(adjusted, min(1., (len(order) - rank) * comparisons[index]['AUC_permutation_p']))
        comparisons[index]['AUC_Holm_p'] = adjusted
    pd.DataFrame(comparisons).to_csv(OUT / 'paired_comparisons.csv', index=False)
    (OUT / 'summary.json').write_text(json.dumps(dict(summary=summary, paired=comparisons,
        methodology=f'Mean +/- sample SD across {len(SEEDS)} fixed seeds. Paired stratified bootstrap of 67 record identifiers (56 negative/11 positive), 5000 replicates jointly across seeds. Mean seed AUC difference, not ensemble AUC. Two-sided paired record-wise permutation test, 5000 replicates, Holm correction across {len(VARIANTS) - 1} AUC comparisons. Intervals condition on these seeds and record independence; they are not population/training-seed uncertainty intervals.'), indent=2), encoding='utf-8')
    print(df[['Variant', 'Seed', 'AUC', 'AP', 'Accuracy', 'Recall', 'DSC', 'ConceptWeightedF1', 'MeanAbsConceptCosine']].to_string(index=False))
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=VARIANTS)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--aggregate-only', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if not args.aggregate_only:
        evaluate(args)
    if all((OUT / f'{v}_seed{s}' / 'completed.json').exists() for v in VARIANTS for s in SEEDS):
        aggregate()
