"""Fresh original-checkpoint predictions, corrected Feature Sum, paired statistics."""

import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[1]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT

import contextlib
import json
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score
from torch.utils.data import DataLoader
from evaluate_multiseed import ROOT, HERE, TEST_CSV, TRAIN_CSV, CONCEPTS, sha, seg_metrics, auc_batch

sys.path.insert(0, str(CODE_ROOT / 'exp_evaluation'))
import eval_clinical_comprehensive as ev
import advanced_models
from exp_baseline import baseline_models as bm, unified_baseline_models as um

OUT = HERE / 'original_baseline_evaluation'
CLASSES = [4, 2, 2, 2, 2, 2, 2]
SPECS = {
    'ResNet50': (ev.ResNet50_MultiModal, 'cls'), 'DenseNet121': (ev.DenseNet121_MultiModal, 'cls'),
    'FusionTransformer': (ev.FusionTransformer, 'cls'), 'MTL_Vanilla': (ev.MTL_ConvNeXt_Vanilla, 'mtl'),
    'B_Baseline': (lambda: ev.SingleModal_Baseline(CLASSES, modality='B'), 'cls_only'),
    'CEUS_Baseline': (lambda: ev.SingleModal_Baseline(CLASSES, modality='CEUS'), 'cls_only'),
    'ABMIL': (lambda: ev.ABMIL_Baseline(CLASSES), 'cls_only'),
    'TransMIL': (lambda: ev.TransMIL_Baseline(CLASSES), 'cls_only'),
    'EarlyFusion': (lambda: ev.Fusion_GCN_Baseline(CLASSES, fusion_type='early'), 'fusion'),
    'LateFusion': (lambda: ev.Fusion_GCN_Baseline(CLASSES, fusion_type='late'), 'fusion'),
    **{n: (getattr(ev, n + '_Baseline'), 'mtl_new') for n in ['MTANet', 'ACSNet', 'NMTNet', 'RMTLNet', 'SAM_MTL']},
    'Advanced_CMGC_Net': (lambda: ev.Advanced_CMGC_Net(CLASSES, bm_dim=10), 'mtl_ours'),
}


@contextlib.contextmanager
def offline_initialization():
    with contextlib.ExitStack() as stack:
        for module in [bm, um, advanced_models]:
            for name in ['convnext_tiny', 'resnet50', 'densenet121']:
                if hasattr(module, name):
                    original = getattr(module, name)
                    stack.enter_context(patch.object(module, name, side_effect=lambda *a, _f=original, **kw: _f(*a, **dict(kw, weights=None))))
        original = um.models.resnet34
        stack.enter_context(patch.object(um.models, 'resnet34', side_effect=lambda **kw: original(weights=None)))
        original_timm = um.timm.create_model
        stack.enter_context(patch.object(um.timm, 'create_model', side_effect=lambda *a, **kw: original_timm(*a, **dict(kw, pretrained=False))))
        yield


def evaluate():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ds = ev.TruePatientLevelDataset(str(DATA_ROOT / 'PreprocessedTestData'), str(TEST_CSV), str(TRAIN_CSV))
    assert len(ds) == 266
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    for name, (constructor, task) in SPECS.items():
        dest = OUT / name
        dest.mkdir(exist_ok=True)
        if name == 'Advanced_CMGC_Net':
            ckpt = CODE_ROOT / 'checkpoints_advanced' / 'best_combined_model.pth'
        else:
            folder = CODE_ROOT / 'exp_baseline' / ('checkpoints_' + name)
            choices = ['best_model.pth', 'best_auc_model.pth'] if task in ['cls', 'mtl'] else ['best_auc_model.pth', 'best_model.pth']
            ckpt = next(folder / n for n in choices if (folder / n).exists())
        manifest = {'checkpoint': str(ckpt), 'checkpoint_sha256': sha(ckpt), 'test_csv_sha256': sha(TEST_CSV),
                    'train_csv_sha256': sha(TRAIN_CSV), 'script_sha256': sha(Path(__file__))}
        done = dest / 'completed.json'
        if done.exists() and json.loads(done.read_text())['manifest'] == manifest:
            continue
        print('START', name, flush=True)
        with offline_initialization():
            model = constructor()
        model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True), strict=True)
        model = model.cuda().eval()
        rows = []
        with torch.inference_mode():
            for batch in loader:
                out = model(*(batch[k].cuda() for k in ['pb', 'pc', 'ubs', 'uv', 'bm']))
                cls = out[4] if task == 'mtl_ours' else out[3] if task == 'fusion' else out[1] if task in ['cls_only', 'mtl_new'] else out[0] if isinstance(out, tuple) else out
                probs = cls.sigmoid().cpu().numpy().ravel()
                seg = out[0] if task in ['fusion', 'mtl_new', 'mtl_ours'] else out[1] if task == 'mtl' else None
                masks = seg.sigmoid().cpu().numpy()[:, 0] if seg is not None else None
                concepts = out[3] if task == 'mtl_ours' else out[2] if task == 'fusion' else out[0] if task == 'cls_only' else None
                cp = [p.softmax(1).cpu().numpy() for p in concepts] if concepts is not None else None
                for i, record in enumerate(batch['patient']):
                    row = dict(Record=record, Image=batch['pc_f'][i], GT=int(batch['mal'][i].item()), Prob=float(probs[i]))
                    if masks is not None:
                        row.update(seg_metrics(masks[i], batch['mask_gt'][i, 0].numpy()))
                    if cp is not None:
                        for j, c in enumerate(CONCEPTS):
                            row[c + '_GT'] = int(batch['clin'][i, j])
                            row[c + '_Pred'] = int(cp[j][i].argmax())
                    rows.append(row)
        df = pd.DataFrame(rows)
        assert np.isfinite(df.select_dtypes('number')).all().all()
        df.to_csv(dest / 'image_predictions.csv', index=False)
        rec = df.groupby('Record').agg(GT=('GT', 'first'), Prob=('Prob', 'mean'))
        rec.to_csv(dest / 'record_predictions.csv')
        m = ev.calculate_classification_metrics(rec.GT, rec.Prob)
        m['AP'] = average_precision_score(rec.GT, rec.Prob)
        if masks is not None:
            m.update({k: float(df[k].mean()) for k in ['DSC', 'IoU', 'HD']})
        done.write_text(json.dumps({'manifest': manifest, 'metrics': m}, indent=2), encoding='utf-8')
        print('DONE', name, m['AUC'], flush=True)
        del model
        torch.cuda.empty_cache()
    test = pd.read_csv(TEST_CSV).set_index('English_Name').sort_index()
    fs = pd.DataFrame({'GT': test.Malignant, 'Prob': (test[CONCEPTS].sum(axis=1) / 16).clip(.0001, .9999)})
    fs.index.name = 'Record'
    (OUT / 'Descriptor_Sum').mkdir(exist_ok=True)
    fs.to_csv(OUT / 'Descriptor_Sum' / 'record_predictions.csv')
    summarize()


def summarize():
    names = ['Descriptor_Sum', *SPECS]
    preds = {n: pd.read_csv(OUT / n / 'record_predictions.csv').set_index('Record').sort_index() for n in names}
    ref = preds['Advanced_CMGC_Net']
    y, a = ref.GT.to_numpy().astype(int), ref.Prob.to_numpy()
    rows = []
    rng = np.random.default_rng(20260912)
    neg, pos = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    indices = np.concatenate([rng.choice(neg, (5000, len(neg))), rng.choice(pos, (5000, len(pos)))], 1)
    by = np.r_[np.zeros(len(neg), int), np.ones(len(pos), int)]
    for n in ['MTANet', 'NMTNet', 'MTL_Vanilla', 'EarlyFusion', 'LateFusion']:
        p = preds[n]
        assert p.index.equals(ref.index) and np.array_equal(y, p.GT)
        b = p.Prob.to_numpy()
        delta = float(auc_batch(y, a) - auc_batch(y, b))
        bs = auc_batch(by, a[indices]) - auc_batch(by, b[indices])
        swap = rng.integers(0, 2, (5000, len(y)), dtype=bool)
        perm = auc_batch(y, np.where(swap, b, a)) - auc_batch(y, np.where(swap, a, b))
        rows.append(dict(Baseline=n, AUC_difference=delta, CI_low=float(np.quantile(bs,.025)), CI_high=float(np.quantile(bs,.975)),
                         p=float((1 + (np.abs(perm) >= abs(delta)-1e-12).sum()) / 5001)))
    last = 0
    for rank, i in enumerate(np.argsort([r['p'] for r in rows])):
        last = max(last, min(1., (len(rows)-rank)*rows[i]['p']))
        rows[i]['Holm_p'] = last
    pd.DataFrame(rows).to_csv(OUT / 'paired_comparisons.csv', index=False)
    metrics = []
    for n, p in preds.items():
        m = ev.calculate_classification_metrics(p.GT, p.Prob)
        metrics.append(dict(Model=n, AP=average_precision_score(p.GT, p.Prob), **m))
    pd.DataFrame(metrics).to_csv(OUT / 'classification_summary.csv', index=False)
    for kind in ['roc', 'pr']:
        fig, ax = plt.subplots(figsize=(9, 7))
        for j, (n, p) in enumerate(preds.items()):
            score = auc_batch(y, p.Prob.to_numpy()) if kind == 'roc' else average_precision_score(y, p.Prob)
            label = 'Feature Sum' if n == 'Descriptor_Sum' else 'OT-CGN' if n == 'Advanced_CMGC_Net' else n.replace('_', ' ')
            kw = {'color':'black', 'linestyle':'-.', 'linewidth':2} if n == 'Descriptor_Sum' else {'color':'red', 'linewidth':2.5} if n == 'Advanced_CMGC_Net' else {'color':plt.cm.tab20(j / 20), 'linewidth':1.1}
            if kind == 'roc':
                x, z, _ = roc_curve(y, p.Prob)
            else:
                z, x, _ = precision_recall_curve(y, p.Prob)
            ax.plot(x, z, label=f'{label} ({score:.4f})', **kw)
        ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel='False positive rate' if kind == 'roc' else 'Recall', ylabel='True positive rate' if kind == 'roc' else 'Precision')
        ax.legend(fontsize=7, loc='lower right' if kind=='roc' else 'lower left')
        ax.grid(alpha=.2)
        fig.tight_layout()
        for ext in ['pdf','png']:
            fig.savefig(OUT / f'Figure4_{kind}_corrected.{ext}', dpi=180)
        plt.close(fig)
    (OUT / 'summary.json').write_text(json.dumps({'paired': rows, 'metrics': metrics, 'scope':'Original single-checkpoint comparisons, not repeated seeds. Stratified record bootstrap and jointly paired permutation, 5000 each; Holm family of five architecture comparisons.'}, indent=2), encoding='utf-8')
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == '__main__':
    evaluate()
