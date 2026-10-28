"""Reaggregate saved feature proxies over true CEUS pairs without inference."""

import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[2]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT

import json
from pathlib import Path
import pandas as pd

def main():
    root = Path(__file__).resolve().parent / 'fast_results_seed11'
    summary = pd.read_csv(root / 'sensitivity_summary.csv')
    for index, row in summary.iterrows():
        folder = root / f'eps{row.Epsilon:g}_iters{int(row.Iterations)}'
        frame = pd.read_csv(folder / 'image_predictions.csv')
        frame['TrueCEUSPair'] = frame.Image.str.lower().str.contains('zy_left', regex=False)
        paired = frame[frame.TrueCEUSPair]
        assert len(frame) == 266 and len(paired) == 67
        assert paired.Record.nunique() == 67
        for column in ['CosineDiscrepancyBefore', 'CosineDiscrepancyAfter', 'NormalizedTransportEntropy']:
            summary.loc[index, column] = paired[column].mean()
        frame.to_csv(folder / 'image_predictions.csv', index=False)
    summary.to_csv(root / 'sensitivity_summary.csv', index=False)
    protocol = json.loads((root / 'protocol.json').read_text())
    protocol['aggregation'] = ('266 legacy image-wise segmentation evaluations; classifier probabilities averaged over 67 record IDs. '
                               'Feature alignment proxies use only the 67 true paired CEUS targets.')
    protocol['proxy_rescoring'] = 'Reaggregated existing image-level proxies; no checkpoint changes or new forward pass.'
    (root / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
