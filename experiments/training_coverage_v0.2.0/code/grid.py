from __future__ import annotations
import os
for _key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(_key,'1')
from pathlib import Path
import hashlib,json,math,time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import base
ROOT=Path(__file__).resolve().parents[1]/'refit_outputs'
CTX={}
def initialize():
    global CTX
    cfg=json.loads((base.ROOT/'artifacts/training_availability_robustness_20261002/protocol.json').read_text())
    CTX={'cfg':cfg,'fingerprint':hashlib.sha256(base.canonical({'protocol':cfg,'adapter_version':'0.2.0'})).hexdigest()}
def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f: json.dump(value,f,indent=2)

def candidate_for(u):
    p=base.CTX['datasets'][u['dataset']]
    return p[p.year.between(2000,u['test_year']-1)].copy().reset_index(drop=True)


def pair_predictions(train,test,model,params):
    feat=base.CTX['features'];seed=base.CTX['cfg']['model_seed']
    trend=base.fit_trend_model(train)
    x=train[feat].to_numpy(float);z=test[feat].to_numpy(float)
    trend_test=trend.predict_trend(test.drop(columns=['yield'],errors='ignore'))
    result={}
    with threadpool_limits(limits=1):
        for variant in ['raw','detrended']:
            estimator=base.make_estimator(model,params,seed)
            y=train['yield'].to_numpy(float) if variant=='raw' else trend.transform(train)
            estimator.fit(x,y)
            prediction=np.asarray(estimator.predict(z),dtype=float)
            if variant=='detrended':prediction+=trend_test
            assert np.isfinite(prediction).all()
            result[variant]=prediction
    return result


def fit_tuning(u,save=True):
    start=time.perf_counter();train=candidate_for(u)
    years=sorted(train.year.unique())[-3:]
    folds=[];scores=[]
    for year in years:
        tr=train[train.year<year];val=train[train.year==year]
        assert len(val)>0 and tr.year.max()<year<u['test_year']
        folds.append({'validation_year':int(year),'train_year_max':int(tr.year.max()),
                      'train_n':len(tr),'validation_n':len(val),
                      'train_rows_hash':hashlib.sha256(base.canonical(tr.row_id.tolist())).hexdigest(),
                      'validation_row_ids':val.row_id.tolist()})
        for model,grid in CTX['cfg']['parameter_grid'].items():
            for idx,params in enumerate(grid):
                preds=pair_predictions(tr,val,model,params)
                for variant,pred in preds.items():
                    scores.append({'model':model,'candidate':idx,'variant':variant,
                                   'validation_year':int(year),'n':len(val),
                                   'sse':float(np.sum((pred-val['yield'].to_numpy())**2))})
    frame=pd.DataFrame(scores)
    selections={};candidates=[]
    for model,grid in CTX['cfg']['parameter_grid'].items():
        vals=[]
        for idx,params in enumerate(grid):
            group=frame[(frame.model==model)&(frame.candidate==idx)]
            v={variant:float(g.sse.sum()/g.n.sum()) for variant,g in group.groupby('variant')}
            vals.append({'model':model,'candidate':idx,'parameters':params,
                         'raw_mse':v['raw'],'detrended_mse':v['detrended'],
                         'joint_mse':.5*(v['raw']+v['detrended'])})
        selections[model]={s:min(range(len(vals)),key=lambda i:(vals[i][s+'_mse'],i))
                           for s in ['raw','detrended','joint']}
        candidates.extend(vals)
    a={'unit':u,'fingerprint':CTX['fingerprint'],'outer_training_row_ids':train.row_id.tolist(),
       'inner_folds':folds,'fold_scores':scores,'candidate_scores':candidates,'selected':selections,
       'fits':36,'seconds':time.perf_counter()-start}
    if save:
        path=ROOT/'tuning'/f'{u["id"]}.json'
        if path.exists():raise FileExistsError(path)
        write_json(path,a)
    return a
