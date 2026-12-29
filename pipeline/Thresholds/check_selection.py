"""Verify S91 and S92 with both recomputation and independent pair counting."""
from pathlib import Path
import subprocess,sys,tempfile
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as d:
 subprocess.run([sys.executable,'-B',str(P/'sensitivity.py'),d],check=True)
 for name in ['S91_fractions_crossed.tsv','S92_one_per_series.tsv']:
  result=pd.read_table(Path(d)/name)
  pd.testing.assert_frame_equal(result,pd.read_table(P.parent/'Tables'/name),atol=1e-10,rtol=1e-10,check_dtype=False)
  print('PASS',name)
scores=pd.read_table(P.parent/'Cutoffs/scores.tsv')
ref=pd.read_table(P.parent/'Tables/S91_fractions_crossed.tsv')
for row in ref.itertuples():
 v=scores[(scores.share>0)&(scores.recipe==row.recipe)&(scores.atlas==row.atlas)&(scores.method==row.method)&(scores.model==row.model)]
 x=np.sort(v[['score_1','score_2','score_3']].values.ravel())
 y=v[['score_4','score_5','score_6']].values.ravel()
 u=sum(np.searchsorted(x,y,side).mean() for side in ['left','right'])/(2*len(x))
 assert abs(u-row.mixed)<1.e-10
print('PASS All mixed-fraction probabilities match direct pair counts with ties split equally.')
