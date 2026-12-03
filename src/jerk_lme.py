"""Linear mixed-effects model for jerk: group x visibility x quarter, random intercept per participant.
Uses each participant's mean jerk in each visibility condition and quarter. Prints Type III Wald tests
(sum-to-zero coding, so each main effect is averaged over the other factors). Run from src after run_all.py."""
import warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from config import RESULTS_DIR as R
warnings.filterwarnings("ignore")

t = pd.read_csv(R / "q1_final_trials.csv")
L = (t.melt(id_vars=["Group", "Subject", "Visibility"], value_vars=["Q1", "Q2", "Q3", "Q4"], var_name="Quarter", value_name="jerk")
       .groupby(["Group", "Subject", "Visibility", "Quarter"], as_index=False).jerk.mean())
print(f"participants: {L.Subject.nunique()}, cells: {len(L)}\n")

f = "jerk ~ C(Group, Sum) * C(Visibility, Sum) * C(Quarter, Sum)"
m = smf.mixedlm(f, L, groups=L.Subject).fit(reml=True)
names = list(m.fe_params.index)
terms = {"Group": ["Group"], "Visibility": ["Visibility"], "Quarter": ["Quarter"],
         "Group x Visibility": ["Group", "Visibility"], "Group x Quarter": ["Group", "Quarter"],
         "Visibility x Quarter": ["Visibility", "Quarter"], "Group x Visibility x Quarter": ["Group", "Visibility", "Quarter"]}
fe = m.fe_params.values; cov = m.cov_params().loc[names, names].values
print(f"{'Effect':30s} {'chi2':>8s} {'df':>3s} {'p':>9s}")
for lab, parts in terms.items():
    idx = [i for i, n in enumerate(names) if n != "Intercept" and sorted(p for p in ["Group", "Visibility", "Quarter"] if f"C({p}" in n) == sorted(parts)]
    b = fe[idx]; V = cov[np.ix_(idx, idx)]
    chi2 = float(b @ np.linalg.solve(V, b)); df = len(idx)
    print(f"{lab:30s} {chi2:8.2f} {df:3d} {stats.chi2.sf(chi2, df):9.4f}")
g = L.groupby(["Group", "Subject"]).jerk.mean()
print(f"\nmean jerk (all cells): controls {g['control'].mean():.3f}, patients {g['patient'].mean():.3f}")
