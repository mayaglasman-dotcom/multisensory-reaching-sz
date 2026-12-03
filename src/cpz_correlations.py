"""Exploratory check: in patients, is antipsychotic dose (chlorpromazine equivalents) related to the main reach measures?
Spearman correlations, patients with a recorded dose only. Run from src after run_all.py."""
import pandas as pd
from scipy import stats
from config import CLINICAL_XLSX, RESULTS_DIR as R

# same ID matching as table_s1.py (reach-task ID -> clinical-sheet Record ID)
ID = {'C02': 'PC-C16', 'C03': 'PC-C18', 'C04': 'PC-C19', 'C05': 'PC-C21', 'C06': 'PC-C22', 'C07': 'PC-C20', 'C08': 'PC-C24', 'C09': 'PC-C25',
      'S02': 'PC-S02', 'S05': 'PC-S06', 'S06': 'PC-S16', 'S07': 'PC-S22', 'S09': 'PC-S12', 'S10': 'PC-S23'}

d = pd.read_excel(CLINICAL_XLSX, 'Demographics')
d = d[d['Record ID'].notna()].copy()
d['Record ID'] = d['Record ID'].astype(str).str.replace(r'\s*\(.*\)\s*$', '', regex=True).str.strip()
d['cpz'] = pd.to_numeric(d['Chlorpromazine equivalent'].astype(str).str.replace(' mg', '').str.strip(), errors='coerce').where(lambda v: v >= 0)

q = pd.read_csv(R / 'q1_final_subject.csv')                       # jerk per quarter and movement time
f = pd.read_csv(R / 'final_measures_subject.csv')[['Subject', 'whole']]
v = pd.read_csv(R / 'reach_definitions_trials.csv')
v = v[v.kept].dropna(subset=['dir_duration', 'smooth_duration'])
path = v.groupby('Subject')[['dir_duration', 'smooth_duration']].agg(['mean', 'median'])
path.columns = ['directness_mean', 'directness_median', 'smoothness_mean', 'smoothness_median']

P = q[q.Group == 'patient'].merge(f, on='Subject').merge(path.reset_index(), on='Subject')
P['RID'] = P.Subject.map(lambda s: ID.get(s, s))
P = P.merge(d[['Record ID', 'cpz']], left_on='RID', right_on='Record ID', how='left')
P = P[P.cpz.notna()]
print(f"patients with a dose: n = {len(P)}\n")

measures = {'Movement time': 'duration', 'Smoothness (mean)': 'smoothness_mean', 'Smoothness (median)': 'smoothness_median',
            'Directness (mean)': 'directness_mean', 'Directness (median)': 'directness_median',
            'Whole-reach jerk': 'whole', 'Jerk Q1': 'Q1', 'Jerk Q2': 'Q2', 'Jerk Q3': 'Q3', 'Jerk Q4': 'Q4'}
for name, col in measures.items():
    r = stats.spearmanr(P.cpz, P[col])
    print(f"{name:20s} rho = {r.statistic:+.2f}, p = {r.pvalue:.3f}")
