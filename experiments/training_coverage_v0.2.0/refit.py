"""Portable single-task adapter. No fitting occurs unless --run is supplied."""
from pathlib import Path
import argparse
import gzip
import json
import sys
sys.dont_write_bytecode=True
import numpy as np
from code import base, grid, global_trend

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit',required=True)
    parser.add_argument('--stage',choices=['grid','tuning'],default='grid')
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--output',default='refit_outputs')
    args=parser.parse_args()
    base.initialize(); grid.initialize(); global_trend.initialize(grid.CTX['cfg']['parameter_grid'])
    if '/' in args.unit or '\\' in args.unit or '..' in args.unit: raise SystemExit('Invalid unit identifier')
    folder=ROOT/'artifacts/training_availability_robustness_20261002'
    if args.stage=='grid':
        with gzip.open(folder/'checkpoints'/(args.unit+'.json.gz'),'rt') as f:record=json.load(f)
        u=record['unit'];_,train,test=base.frames(u)
        assert train.row_id.tolist()==record['train_row_ids'] and test.row_id.tolist()==record['test_row_ids']
        plan={'unit':u,'stage':'grid','train_rows':len(train),'test_rows':len(test),'planned_model_fits':18}
    else:
        record=json.loads((folder/'tuning'/(args.unit+'.json')).read_text());u=record['unit']
        train=grid.candidate_for(u)
        assert train.row_id.tolist()==record['outer_training_row_ids']
        plan={'unit':u,'stage':'tuning','train_rows':len(train),'planned_model_fits':36}
    print(json.dumps({**plan,'executing_fits':args.run}),flush=True)
    if not args.run:return
    output=(ROOT/args.output).resolve()
    if not output.is_relative_to(ROOT) or output.exists(): raise SystemExit('Output must be a new directory within the package')
    output.mkdir(parents=True)
    if args.stage=='tuning':
        result=grid.fit_tuning(u,save=False)
    else:
        outputs={}
        for model,candidates in grid.CTX['cfg']['parameter_grid'].items():
            for index,params in enumerate(candidates):
                for variant,pred in grid.pair_predictions(train,test,model,params).items():
                    outputs[f'{model}__c{index}__{variant}']={'prediction':pred.tolist(),'mse':float(np.mean((pred-test['yield'])**2))}
        globals_,_=global_trend.global_predictions(train,test)
        for key,item in globals_.items():
            outputs[key+'__global']={**item,'mse':float(np.mean((np.asarray(item['prediction'])-test['yield'])**2))}
        result={'unit':u,'train_row_ids':train.row_id.tolist(),'test_row_ids':test.row_id.tolist(),
                'yield':test['yield'].tolist(),'outputs':outputs,'new_model_fits':18}
    (output/(args.unit+'.json')).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
