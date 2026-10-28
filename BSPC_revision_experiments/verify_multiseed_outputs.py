"""Validate exported predictions, metrics, and unchanged input/checkpoint hashes."""

import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[1]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT

import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from evaluate_multiseed import HERE, OUT, TEST_CSV, TRAIN_CSV, VARIANTS, SEEDS, sha, models
from pathlib import Path


def verify():
    test = pd.read_csv(TEST_CSV).set_index('English_Name')
    rows = []
    for v in VARIANTS:
        for seed in SEEDS:
            run = f'{v}_seed{seed}'
            d = json.loads((OUT / run / 'completed.json').read_text())
            m = d['manifest']
            assert m['checkpoint_sha256'] == sha(HERE / 'multiseed_results' / run / 'best_combined_model.pth')
            assert m['test_csv_sha256'] == sha(TEST_CSV)
            assert m['train_csv_sha256'] == sha(TRAIN_CSV)
            assert m['model_code_sha256'] == sha(Path(models.__file__))
            assert m['evaluator_sha256'] == sha(HERE / 'evaluate_multiseed.py')
            images = pd.read_csv(OUT / run / 'image_predictions.csv')
            records = pd.read_csv(OUT / run / 'record_predictions.csv').set_index('Record')
            assert len(images) == 266 and len(records) == 67
            assert not images.duplicated(['Record', 'Image']).any()
            assert set(records.index) == set(test.index)
            assert np.array_equal(records.GT, test.loc[records.index, 'Malignant'])
            assert np.allclose(images.groupby('Record').Prob.mean(), records.Prob)
            assert np.allclose(images.groupby('Record').DSC.mean(), records.DSC)
            assert np.isfinite(images.select_dtypes('number')).all().all()
            if v != 'No_GCN':
                assert np.array_equal(images.Internal_Echo_GT, test.loc[images.Record, 'Internal_Echo'])
                assert images.MeanAbsConceptCosine.between(0, 1).all()
            assert abs(roc_auc_score(records.GT, records.Prob) - d['metrics']['AUC']) < 1e-12
            rows.append(dict(Variant=v, Seed=seed, **d['metrics']))
    summary = json.loads((OUT / 'summary.json').read_text())['summary']
    df = pd.DataFrame(rows)
    for v in VARIANTS:
        for k, stats in summary[v].items():
            if k == 'Parameters':
                continue
            values = df.loc[df.Variant == v, k]
            assert abs(values.mean() - stats['mean']) < 1e-12
            assert abs(values.std(ddof=1) - stats['sd']) < 1e-12
    report = dict(status='PASS', runs=15, image_predictions=3990, record_predictions=1005,
                  checks=['checkpoint/input/code SHA256 unchanged', 'all records and corrected targets match',
                          'image-to-record aggregation', 'finite outputs', 'AUC recomputation', 'mean and sample SD recomputation'])
    (OUT / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    verify()
