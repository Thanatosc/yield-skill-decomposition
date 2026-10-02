from __future__ import annotations
import os
for _key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(_key,'1')
from pathlib import Path
import hashlib,json,math,time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .models import make_estimator
from .trend import fit_trend_model
CTX={}
ROOT=Path(__file__).resolve().parents[1]
def initialize():
    global CTX
    cfg=json.loads((ROOT/'artifacts/training_availability_20261002/protocol.json').read_text())
    panel_path=ROOT/'yield-skill-decomposition/data/processed/phase2/phase2_observed_panel.csv'
    with panel_path.open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
    assert actual.upper()==cfg['panel_sha256']
    panel=pd.read_csv(panel_path,dtype={'county_fips':str,'row_id':str})
    manifest=json.loads(panel_path.with_suffix('.manifest.json').read_text())
    datasets={f'{s.lower()}_{c}':g.sort_values('row_id').reset_index(drop=True) for (s,c),g in panel.groupby(['state_alpha','crop'])}
    CTX={'cfg':cfg,'datasets':datasets,'features':manifest['feature_columns']}

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def priority_seed(dataset,year,mechanism,seed):
    return int.from_bytes(hashlib.sha256(f'{dataset}|{year}|{mechanism}|{seed}'.encode()).digest()[:8],'little')


def selected_positions(candidate,u):
    n=len(candidate)
    if u['mechanism']=='full': return np.arange(n,dtype=int)
    rng=np.random.default_rng(priority_seed(u['dataset'],u['test_year'],u['mechanism'],u['mask_seed']))
    if u['mechanism']=='random_rows':
        order=rng.permutation(n)
    else:
        col='county_fips' if u['mechanism']=='county_history' else 'year'
        vals=candidate[col].to_numpy()
        groups=np.sort(np.unique(vals))
        groups=groups[rng.permutation(len(groups))]
        order=np.concatenate([rng.permutation(np.flatnonzero(vals==group)) for group in groups])
    keep=int(math.floor(n*u['retained_fraction']))
    return np.sort(order[:keep])


def frames(u):
    panel=CTX['datasets'][u['dataset']]
    candidate=panel[panel.year.between(CTX['cfg']['training_start_year'],u['test_year']-1)].reset_index(drop=True)
    test=panel[panel.year==u['test_year']].reset_index(drop=True)
    train=candidate.iloc[selected_positions(candidate,u)].copy()
    assert len(test)>0 and train.year.nunique()>=2
    assert train.year.max()<test.year.min()
    assert not set(train.row_id)&set(test.row_id)
    return candidate,train,test
