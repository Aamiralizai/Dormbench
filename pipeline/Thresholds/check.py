"""Verify all supplementary tables S84 through S90 against frozen derived inputs."""
from pathlib import Path
import tempfile,subprocess,sys
import pandas as pd
p=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as d:
 subprocess.run([sys.executable,'-B',str(p/'analyse.py'),d],check=True)
 files=list(Path(d).glob('*.tsv'))
 assert len(files)==9
 for path in files:
  ref=(p.parent/'Tables' if path.name.startswith('S') else p)/path.name
  pd.testing.assert_frame_equal(pd.read_table(path),pd.read_table(ref),rtol=1e-8,atol=1e-9,check_dtype=False)
  print('PASS',path.name)
