"""Check the dense totals reported for the shared-input extension."""
from pathlib import Path
import pandas as pd

data = pd.read_csv(Path(__file__).resolve().parent / 'results' / 'checked.csv')
assert len(data) == 160
dense = data[data['rank'] == 0]
assert set(dense['model']) == {f'base_{i}_{w}' for i in range(4) for w in (32, 48, 64, 96, 128)}
expected = {0.02: [112, 112, 117, 6], 0.10: [412, 452, 555, 17]}
for budget, values in expected.items():
    rows = dense[dense['budget'] == budget]
    assert len(rows) == 20
    actual = [int(rows[c].sum()) for c in ['previous', 'box', 'joint', 'separated_impossible']]
    assert actual == values, (budget, actual, values)
    print(f'Dense budget {budget:.2f}: independent, separated, shared, separated obstructions = {actual}')
