"""Recompute the five-rule pilot table from per-depth counts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .studies import probability_metrics

HERE = Path(__file__).resolve().parent

def summary(results=HERE / 'results'):
    manifest = json.loads((HERE / 'inputs/manifest.json').read_text())
    instances = {x['id']: x for x in manifest['instances']}
    rows = []
    for p in Path(results).glob('b/*/*/result.json'):
        record = json.loads(p.read_text())
        depths = json.loads((p.parent / 'depths.json').read_text())
        final = depths[-1]
        assert [x['depth'] for x in depths] == list(range(1, 6))
        counts = np.asarray(final['counts'])
        assert counts.sum() == 10000
        observed = probability_metrics(counts / counts.sum(), instances[record['instance_id']])
        for key in ('p_optimal', 'p_feasible'):
            assert abs(observed[key] - record[key]) < 1e-12
        rows.append(record)
    frame = pd.DataFrame(rows)
    assert len(instances) == 20 and len(frame) == 100
    assert not frame.duplicated(['instance_id', 'condition']).any()
    assert frame.groupby('condition').size().eq(20).all()
    return frame.groupby('condition')[['delta', 'p_optimal', 'exact_p_optimal', 'p_feasible']].mean().sort_values('p_optimal', ascending=False)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=HERE / 'results')
    args = parser.parse_args()
    print(summary(args.results).to_string())
