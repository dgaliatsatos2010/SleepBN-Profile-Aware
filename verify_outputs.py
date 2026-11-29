"""Compare regenerated outputs with the archived numerical tables; not a new independent validation."""
from pathlib import Path
import pandas as pd
P = Path(__file__).resolve().parent
for folder, files in {
    'single_outcome': ['metrics.csv', 'summary.csv', 'cramers_v.csv'],
    'joint_outcome': ['joint_metrics.csv', 'joint_summary.csv', 'class_metrics.csv', 'confusion.csv', 'sensitivity.csv'],
    'stability_and_inference': ['bootstrap_structure.csv', 'bootstrap_edges.csv', 'conditional_intervals.csv', 'joint_edges_verified.csv', 'Figure6_probability_values.csv']
}.items():
    for f in files:
        a = pd.read_csv(P/folder/f, keep_default_na=False)
        b = pd.read_csv(P/'reference_results'/f, keep_default_na=False)
        pd.testing.assert_frame_equal(a,b,check_exact=False,rtol=1e-10,atol=1e-10)
        print('PASS',f)
