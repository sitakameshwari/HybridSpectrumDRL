#!/usr/bin/env python3
"""Entry point for HybridSpectrumDRL."""
import argparse,itertools,json
from pathlib import Path
import pandas as pd
import torch
import yaml
from src.config import config,validate
from src.baselines import BASELINES,ABLATIONS,METHODS
from src.evaluation.benchmark import ExperimentRunner,save_csv
from src.evaluation.robustness import condition_sets
from src.evaluation.visualization import generate
EXPERIMENTS=('benchmark','ablation','congestion','robustness','drift','burst','latency','extended','tune','all')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['quick','development','full'],default='quick'); p.add_argument('--experiment',choices=EXPERIMENTS,default='benchmark'); p.add_argument('--config',type=Path,help='YAML overrides'); p.add_argument('--methods',nargs='+',choices=METHODS); p.add_argument('--seeds',nargs='+',type=int); p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto'); p.add_argument('--output',type=Path,default=Path('outputs/run')); p.add_argument('--resume',action='store_true',help='Reuse completed matching method/seed checkpoints'); p.add_argument('--matched-safety',action='store_true'); p.add_argument('--no-plots',action='store_true'); p.add_argument('--plot-only',type=Path,help='Regenerate figures from an existing experiment folder'); p.add_argument('--episodes',type=int); p.add_argument('--slots',type=int); p.add_argument('--test-episodes',type=int)
    args=p.parse_args()
    if args.plot_only: generate(args.plot_only); return
    c=config(args.mode,args.config)
    for arg,k in [(args.episodes,'train_episodes'),(args.slots,'slots'),(args.test_episodes,'test_episodes')]:
        if arg is not None:c[k]=arg
    if args.episodes is not None: c['warmstart_episodes']=min(c['warmstart_episodes'],max(0,args.episodes-1))
    if args.seeds is not None:c['seeds']=args.seeds
    if args.matched_safety:c['matched_safety']=True
    validate(c)
    if args.device=='cuda' and not torch.cuda.is_available():p.error('CUDA is not available')
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    seeds=c['seeds']; output=args.output; output.mkdir(parents=True,exist_ok=True)
    exps=EXPERIMENTS[:-2] if args.experiment=='all' else [args.experiment]
    runner=ExperimentRunner(c,output,device,args.resume)
    for exp in exps:
        methods=tuple(args.methods) if args.methods else (('hybrid',)+ABLATIONS if exp=='ablation' else ('hybrid','dqn','no_adapt') if exp in ('drift','burst') else ('hybrid','dqn','ddqn','predictive_dqn','dyna','ppo_lagrangian') if exp=='extended' else ('hybrid',)+BASELINES)
        if exp in ('benchmark','ablation'): folder=runner.benchmark(methods,seeds,exp)
        elif exp in ('congestion','robustness','drift','burst'): folder=runner.conditions(methods,seeds,exp,condition_sets(c,exp))
        elif exp=='latency': folder=runner.latency(methods,seeds)
        elif exp=='extended':
            ext={**c,'train_episodes':c['extended_episodes'],'warmstart_episodes':min(c['warmstart_episodes'],c['extended_episodes']-1)}; folder=ExperimentRunner(ext,output/'extended_run',device,args.resume).benchmark(methods,seeds,'extended')
        elif exp=='tune':
            folder=output/'tune'; folder.mkdir(exist_ok=True); rows=[]
            for method in (args.methods or ['hybrid','dqn','ddqn','a2c','ppo','drqn','predictive_dqn','dyna','ppo_lagrangian']):
                candidates=[{'reward_weights':[1.,b,m,d]} for b,m,d in itertools.product([1.,2.,4.],[.25,.5,1.],[.05,.1,.2])] if method=='hybrid' else [{'lr_policy' if method in ('a2c','ppo','ppo_lagrangian') else 'lr_q':lr} for lr in [1e-4,3e-4,1e-3]]
                for i,over in enumerate(candidates):
                    cc={**c,**over}; r=ExperimentRunner(cc,folder/method/f'candidate_{i}',device,args.resume); ck,_,_=r.train(method,0); vals,_=r.evaluate(method,0,ck,condition='validation',test_seed=c['validation_seed']); v=pd.DataFrame(vals); a,b,m,d=c['reward_weights']; score=float((a*v.normalized_throughput-b*v.interference_probability-m*v.tx_power_w/max(c['powers_w'])-d*v.switch_rate).mean()); rows.append(dict(method=method,candidate=i,overrides=json.dumps(over),validation_mean_reward=score)); save_csv(rows,folder/'validation_grid.csv')
            df=pd.DataFrame(rows); best=df.loc[df.groupby('method').validation_mean_reward.idxmax()]; save_csv(best,folder/'selected.csv'); (folder/'selected_overrides.yaml').write_text(yaml.safe_dump({r.method:json.loads(r.overrides) for r in best.itertuples()}))
        if not args.no_plots and exp!='tune': generate(folder)
        print(f'Completed {exp}: {folder}',flush=True)
        runner.resume=True
if __name__=='__main__': main()
