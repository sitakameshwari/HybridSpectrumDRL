"""Train/evaluate checkpointed runs; seed-level CSVs are the statistical units."""
import hashlib,json,time,platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from src.config import seed_everything
from src.environment.crn_environment import CRNEnvironment
from src.models.hybrid_agent import Agent,HYBRIDS
from src.training.pretrain import initialize
from src.training.joint_training import episode
from src.training.online_adaptation import enable_adaptation
from .metrics import convergence,recovery
from .statistical_tests import summary_table,paired_tests


def fingerprint(c): return hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()[:12]
def save_csv(rows,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    df=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(path,index=False); return df

def grouped_seed(df,groups=('method','seed')):
    excluded={'episode','slot','test_seed',*groups}; cols=[k for k in df.select_dtypes(include='number') if k not in excluded]
    out=df.groupby(list(groups),sort=False,dropna=False)[cols].mean().reset_index()
    # Equal-length episodes: pool per-user rates and powers before computing non-linear statistics.
    rate_cols=[k for k in out.columns if k.startswith('su_rate_')]
    if rate_cols:
        x=out[rate_cols].to_numpy(float); n=np.isfinite(x).sum(1); x=np.nan_to_num(x); ss=(x*x).sum(1)
        out['fairness']=np.divide(x.sum(1)**2,n*ss,out=np.zeros(len(x)),where=ss>0)
    if 'power_w' in out and 'throughput_mbps' in out: out['energy_efficiency_bits_j']=out['throughput_mbps']*1e6/out['power_w'].clip(lower=1e-12)
    return out

class ExperimentRunner:
    def __init__(self,c,output,device='cpu',resume=False):
        self.c=c; self.root=Path(output); self.root.mkdir(parents=True,exist_ok=True); self.device=device; self.resume=resume; self.sig=fingerprint(c); self.cache=self.root/'checkpoints'/self.sig
        self.cache.mkdir(parents=True,exist_ok=True)
        (self.root/'config_resolved.yaml').write_text(yaml.safe_dump(c,sort_keys=False)); (self.root/'environment.json').write_text(json.dumps({'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'device':str(device),'cuda':torch.version.cuda,'fingerprint':self.sig},indent=2))
    def checkpoint(self,method,seed): return self.cache/method/f'seed_{seed}.pt'
    def train(self,method,seed):
        c=self.c; ck=self.checkpoint(method,seed); ck.parent.mkdir(parents=True,exist_ok=True); hist=ck.with_suffix('.training.csv'); pre=ck.with_suffix('.pretrain.csv')
        if self.resume and ck.exists() and hist.exists():
            print(f'Reusing {method} seed={seed}',flush=True); return ck,pd.read_csv(hist) if hist.stat().st_size>1 else pd.DataFrame(),pd.read_csv(pre) if pre.exists() and pre.stat().st_size>1 else pd.DataFrame()
        seed_everything(seed,c['threads']); agent=Agent(c,method,seed,self.device); env=CRNEnvironment(c,seed)
        print(f'Training {method} seed={seed}',flush=True); pl=initialize(agent,c,seed); rows=[]; start=time.monotonic()
        if method not in ('random','heuristic'):
            for ep in range(c['train_episodes']):
                agent.decay_lr(ep); env.reset(); warm=method in HYBRIDS-{'no_pretrain','mb_only'} and ep<c['warmstart_episodes']
                m,_=episode(env,agent,c['slots'],ep,train=True,warmstart=warm)
                rows.append(dict(method=method,seed=seed,episode=ep+1,phase='warmstart' if warm else 'train',**m,**agent.last_loss))
                if (ep+1)%max(1,c['train_episodes']//5)==0: print(f'  {ep+1}/{c["train_episodes"]} episodes; throughput={m["throughput_mbps"]:.3f} Mbps',flush=True)
        # Write logs then atomically publish checkpoint; never reuse partially saved run.
        hdf=save_csv(rows,hist); pdf=save_csv(pl,pre)
        tmp=ck.with_suffix('.tmp'); torch.save({'agent':agent.state_dict(),'config':c,'method':method,'seed':seed,'parameters':agent.parameters_count(),'train_seconds':time.monotonic()-start},tmp); tmp.replace(ck)
        return ck,hdf,pdf
    def load(self,method,seed,ck,c=None,device=None):
        c=c or self.c; device=device or self.device; seed_everything(seed+100,c['threads']); a=Agent(c,method,seed+100,device)
        # Only load locally created checkpoints; do not load untrusted pickle files.
        data=torch.load(ck,map_location=device,weights_only=False); a.load_state_dict(data['agent']); return a,data
    def evaluate(self,method,seed,ck,c=None,condition='medium',episodes=None,adapt=False,drift=False,burst=False,trace=False,latency=False,device=None,test_seed=None):
        c=c or self.c; a,data=self.load(method,seed,ck,c,device); test_seed=seed+100 if test_seed is None else test_seed; env=CRNEnvironment(c,test_seed); use_adapt=enable_adaptation(a) if adapt and c['adaptation'] else False
        episodes=episodes or c['test_episodes']; rows=[]; traces=[]
        for ep in range(episodes):
            env.reset(p01=.2 if drift and ep+1>=c['drift_episode'] else None)
            slots=c['burst_slots'] if burst else c['slots']
            m,t=episode(env,a,slots,ep,adapt=use_adapt,burst=burst,trace=trace,measure_latency=latency)
            rows.append(dict(method=method,seed=seed,test_seed=test_seed,condition=condition,episode=ep+1,adaptation=use_adapt,parameters=data['parameters'],**m))
            traces.extend(dict(method=method,seed=seed,condition=condition,episode=ep+1,**r) for r in t)
        return rows,traces
    def benchmark(self,methods,seeds,experiment='benchmark'):
        folder=self.root/experiment; folder.mkdir(exist_ok=True); rows=[]; training=[]; pretraining=[]; traces=[]; conv=[]
        for seed in seeds:
            for method in methods:
                ck,h,p=self.train(method,seed)
                if len(h):
                    training.append(h); conv.append(dict(method=method,seed=seed,convergence_episode=convergence(h.throughput_mbps,self.c['convergence_window'],self.c['convergence_hold'],self.c['convergence_fraction'])))
                if len(p): pretraining.append(p.assign(method=method,seed=seed))
                r,t=self.evaluate(method,seed,ck,condition=self.c['scenario'],trace=(method=='hybrid' and seed==seeds[0]))
                rows.extend(r); traces.extend(t); save_csv(rows,folder/'episode_metrics.csv')
        if training: save_csv(pd.concat(training,ignore_index=True),folder/'training.csv')
        if pretraining: save_csv(pd.concat(pretraining,ignore_index=True),folder/'pretraining.csv')
        if traces: save_csv(traces,folder/'spectrum_trace.csv')
        df=grouped_seed(pd.DataFrame(rows)); df=save_csv(df,folder/'seed_metrics.csv'); save_csv(summary_table(df),folder/'summary.csv'); save_csv(paired_tests(df),folder/'statistical_tests.csv'); save_csv(conv,folder/'convergence.csv')
        return folder
    def conditions(self,methods,seeds,experiment,conditions):
        folder=self.root/experiment; folder.mkdir(exist_ok=True); rows=[]; traces=[]; recoveries=[]
        for seed in seeds:
            for method in methods:
                ck,_,_=self.train(method,seed)
                for name,over,opts in conditions:
                    c={**self.c,**over}; print(f'Evaluating {method} seed={seed} condition={name}',flush=True)
                    r,t=self.evaluate(method,seed,ck,c=c,condition=name,**opts); rows.extend(r); traces.extend(t)
                    if opts.get('drift'):
                        re=recovery([v['throughput_mbps'] for v in r],c['drift_episode']-1,c['recovery_window'],c['recovery_fraction']); recoveries.append(dict(method=method,seed=seed,condition=name,recovery_episodes=re,censored=not np.isfinite(re),post_shift_episodes=len(r)-c['drift_episode']+1))
                    if opts.get('burst') and t:
                        # Recovery after burst ends, using pre-burst target rather than peak traffic.
                        from .metrics import recovery as rec
                        x=np.array([v['throughput_mbps'] for v in t]); before=x[:c['burst_start']]; after=x[c['burst_end']:]; combined=np.r_[before,after]; re=rec(combined,len(before),min(c['recovery_window'],len(before)),c['recovery_fraction']); recoveries.append(dict(method=method,seed=seed,condition=name,recovery_slots=re,censored=not np.isfinite(re),post_shift_slots=len(after)))
                    save_csv(rows,folder/'episode_metrics.csv')
        df=grouped_seed(pd.DataFrame(rows),('method','seed','condition')); save_csv(df,folder/'seed_metrics.csv'); save_csv(summary_table(df,('method','condition')),folder/'summary.csv')
        if traces: save_csv(traces,folder/'slot_metrics.csv')
        if recoveries: save_csv(recoveries,folder/'recovery.csv')
        return folder
    def latency(self,methods,seeds):
        folder=self.root/'latency'; folder.mkdir(exist_ok=True); rows=[]
        for seed in seeds:
            for method in methods:
                ck,_,_=self.train(method,seed)
                # Dedicated measured CPU pass; no extrapolation to embedded devices.
                for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
                    a,d=self.load(method,seed,ck,device=device); env=CRNEnvironment(self.c,seed+100)
                    episode(env,a,10); env.reset(); m,_=episode(env,a,self.c['latency_repeats'],measure_latency=True)
                    rows.append(dict(method=method,seed=seed,device=device,parameters=d['parameters'],**{k:v for k,v in m.items() if k.startswith('decision_ms_')},cpu=platform.processor() or platform.machine(),gpu=torch.cuda.get_device_name(0) if device=='cuda' else '',deadline_ms=self.c['slot_seconds']*1000,**{'within_deadline':m['decision_ms_max']<=self.c['slot_seconds']*1000}))
        df=save_csv(rows,folder/'latency.csv'); save_csv(summary_table(df,('method','device')),folder/'summary.csv'); return folder
