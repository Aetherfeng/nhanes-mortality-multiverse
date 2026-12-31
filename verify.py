from pathlib import Path
import ast,csv,hashlib
for line in Path('SHA256SUMS').read_text().splitlines():
    expected,name=line.split('  ',1)
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==expected,name
for f in Path('.').rglob('*.py'):
    if not any(p.startswith('.') for p in f.parts):
        ast.parse(f.read_text(encoding='utf8'))
import pandas as pd
d=pd.read_parquet('results/all_multiverse_specs_v1.parquet')
assert len(d)==29376 and d.converged.all() and d.exposure.nunique()==9 and len(d.columns)==27
print('Release checks passed')
