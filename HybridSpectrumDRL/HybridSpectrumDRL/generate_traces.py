#!/usr/bin/env python3
"""Export independent synthetic occupancy traces and observed CRN logs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from src.config import config,scenario_values
from src.environment.occupancy import generate_trace
from src.models.lstm_predictor import windows
from src.environment.crn_environment import CRNEnvironment

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--mode',choices=['quick','development','full'],default='quick'); p.add_argument('--config'); p.add_argument('--output',type=Path,default=Path('outputs/traces')); p.add_argument('--seed',type=int,default=0); p.add_argument('--slots',type=int,default=1000); a=p.parse_args(); c=config(a.mode,a.config); a.output.mkdir(parents=True,exist_ok=True); _,p01,p10=scenario_values(c)
    for name,seed,n in [('train',a.seed+10000,c['pretrain_slots']),('validation',c['validation_seed']+20000,max(c['history']+1,c['pretrain_slots']//10)),('test',a.seed+100,max(c['history']+1,a.slots))]:
        trace=generate_trace(n,c['channels'],p01,p10,seed); x,y=windows(trace,c['history']); pd.DataFrame(trace,columns=[f'channel_{i}' for i in range(c['channels'])]).to_csv(a.output/f'{name}_occupancy.csv',index_label='slot'); np.savez_compressed(a.output/f'{name}_windows.npz',X=x,y=y)
    # Illustrative raw simulator trace with a uniform random channel/power policy.
    env=CRNEnvironment(c,a.seed); rng=np.random.default_rng(a.seed+30000); rows=[]
    for t in range(a.slots):
        s=env.states(); actions=rng.integers(0,env.A,env.n); _,r,info=env.step(actions)
        for i in range(env.n):
            row=dict(slot=t,user=i,action=int(actions[i]),reward=float(r[i]),throughput_mbps=float(info['throughput'][i]),collision=int(info['collision'][i]),power_w=float(info['power'][i]),arrivals=int(info['arrivals'][i]),queue=int(info['queue_before'][i]),served=int(info['served'][i]),dropped=int(info['dropped'][i]),violation=int(info['violation'])); row.update({f'state_{j}':float(v) for j,v in enumerate(s[i])}); rows.append(row)
    pd.DataFrame(rows).to_csv(a.output/'random_policy_simulator_trace.csv',index=False); print(f'Exported traces to {a.output}')
if __name__=='__main__': main()
