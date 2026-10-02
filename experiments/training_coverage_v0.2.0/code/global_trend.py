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
CTX={}
def initialize(grid):
    global CTX
    CTX={'grid':grid}

def global_values(trend,frame):
    if trend.global_coefficients is None:
        return np.full(len(frame),trend.global_mean,dtype=float)
    slope,intercept=trend.global_coefficients
    return slope*frame.year.to_numpy(dtype=float)+intercept


def global_predictions(train,test,grid=None):
    trend=base.fit_trend_model(train)
    feat=base.CTX['features'];x=train[feat].to_numpy(float);z=test[feat].to_numpy(float)
    y=train['yield'].to_numpy(float)-global_values(trend,train)
    addition=global_values(trend,test.drop(columns=['yield'],errors='ignore'))
    outputs={}
    with threadpool_limits(limits=1):
        for model,candidates in (grid or CTX['grid']).items():
            for idx,params in enumerate(candidates):
                est=base.make_estimator(model,params,base.CTX['cfg']['model_seed'])
                est.fit(x,y)
                p=np.asarray(est.predict(z),dtype=float)+addition
                assert np.isfinite(p).all()
                outputs[f'{model}__c{idx}']={'prediction':p.tolist(),'parameters':params}
    return outputs,trend
