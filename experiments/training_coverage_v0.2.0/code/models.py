from __future__ import annotations
from typing import Any,Mapping
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

def make_estimator(model_name: str, parameters: Mapping[str, Any], seed: int) -> Any:
    values = dict(parameters)
    if model_name == 'ridge':
        return Pipeline([('scale', StandardScaler()), ('model', Ridge(alpha=float(values['alpha'])))])
    if model_name == 'xgboost':
        return XGBRegressor(objective='reg:squarederror', tree_method='hist', random_state=int(seed), n_jobs=1, verbosity=0, **values)
    raise ValueError(f'unknown Phase 2 model: {model_name}')
