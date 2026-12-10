"""Generate 600-dpi PNG and vector PDF plots from measured CSVs only."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
LABELS={'throughput_mbps':'Per-SU throughput (Mbps)','interference_probability':'Collision probability','violation_probability':'Constraint-violation probability','power_w':'Average power (W)','energy_efficiency_bits_j':'Energy efficiency (bits/J)','fairness':"Jain's fairness index",'average_reward':'Average reward','prediction_mse':'Occupancy prediction MSE','fusion_weight':'Model-free fusion weight','decision_ms_mean':'Mean decision latency (ms)','decision_ms_max':'Maximum decision latency (ms)'}
def read(path):
    return pd.read_csv(path) if path.exists() and path.stat().st_size>1 else pd.DataFrame()
def finish(fig,folder,name):
    fig.tight_layout(); fig.savefig(folder/f'{name}.png',dpi=600,bbox_inches='tight'); fig.savefig(folder/f'{name}.pdf',bbox_inches='tight'); plt.close(fig)
def bar(df,metric,folder,name):
    g=df[df.metric==metric].dropna(subset=['mean'])
    if g.empty:return
    fig,ax=plt.subplots(figsize=(max(6,.6*len(g)),4)); y=g['mean'].to_numpy(); lo=g['ci_lower'].to_numpy(); hi=g['ci_upper'].to_numpy(); err=np.vstack([np.maximum(0,y-lo),np.maximum(0,hi-y)]); err=np.nan_to_num(err)
    ax.bar(g.method,y,yerr=err,capsize=3); ax.tick_params(axis='x',rotation=42); ax.set_ylabel(LABELS.get(metric,metric)); ax.grid(axis='y',alpha=.2); finish(fig,folder,name)
def curves(df,x,y,folder,name,group='method'):
    if df.empty or y not in df or x not in df:return
    fig,ax=plt.subplots(figsize=(7,4))
    for label,g in df.groupby(group,sort=False):
        p=g.groupby(x)[y].agg(['mean','std']).reset_index(); ax.plot(p[x],p['mean'],label=str(label)); sd=p['std'].fillna(0); ax.fill_between(p[x],p['mean']-sd,p['mean']+sd,alpha=.12)
    ax.set_xlabel('Episode' if x=='episode' else 'Time slot'); ax.set_ylabel(LABELS.get(y,y)); ax.legend(fontsize=7,ncol=2); ax.grid(alpha=.2); finish(fig,folder,name)
def generate(folder):
    folder=Path(folder); out=folder/'figures'; out.mkdir(exist_ok=True); s=read(folder/'summary.csv'); tr=read(folder/'training.csv'); ep=read(folder/'episode_metrics.csv'); se=read(folder/'seed_metrics.csv'); trace=read(folder/'spectrum_trace.csv'); slot=read(folder/'slot_metrics.csv')
    if not s.empty and 'condition' not in s and 'device' not in s:
        for metric in ('throughput_mbps','interference_probability','violation_probability','power_w','energy_efficiency_bits_j','fairness'): bar(s,metric,out,metric)
    if not tr.empty:
        curves(tr,'episode','average_reward',out,'reward_convergence'); curves(tr,'episode','throughput_mbps',out,'throughput_convergence'); curves(tr.dropna(subset=['fusion_weight']),'episode','fusion_weight',out,'fusion_weight')
    if not trace.empty:
        trace=trace[trace.episode==trace.episode.min()]; busy=[k for k in trace if k.startswith('busy_')]; pred=[k for k in trace if k.startswith('pred_')]
        if busy:
            fig,ax=plt.subplots(figsize=(7,3)); im=ax.imshow(trace[busy].to_numpy().T,aspect='auto',interpolation='nearest',vmin=0,vmax=1); ax.set_xlabel('Time slot'); ax.set_ylabel('Channel'); ax.set_yticks(range(len(busy)),range(1,len(busy)+1)); fig.colorbar(im,ax=ax,label='Busy state'); finish(fig,out,'occupancy_heatmap')
        if pred:
            fig,ax=plt.subplots(figsize=(7,3.5)); ax.step(trace.slot,trace[busy[0]],where='post',label='Actual busy state'); ax.plot(trace.slot,trace[pred[0]],label='Predicted busy probability'); ax.set_xlabel('Time slot'); ax.set_ylabel('Occupancy'); ax.set_ylim(-.05,1.05); ax.legend(); finish(fig,out,'occupancy_prediction')
    if not se.empty and 'throughput_mbps' in se and 'interference_probability' in se and 'condition' not in se:
        fig,ax=plt.subplots(figsize=(6,4))
        for method,g in se.groupby('method',sort=False): ax.scatter(g.interference_probability,g.throughput_mbps,label=method,s=22)
        ax.set_xlabel('Collision probability'); ax.set_ylabel('Per-SU throughput (Mbps)'); ax.legend(fontsize=6,ncol=2); finish(fig,out,'throughput_interference_tradeoff')
    if not s.empty and 'condition' in s:
        for metric in ('throughput_mbps','interference_probability','violation_probability','fairness'):
            q=s[s.metric==metric]
            if q.empty:continue
            fig,ax=plt.subplots(figsize=(max(7,len(q.condition.unique())*.9),4)); pivot=q.pivot(index='condition',columns='method',values='mean'); pivot.plot(kind='bar',ax=ax); ax.set_ylabel(LABELS[metric]); ax.set_xlabel('Condition'); ax.legend(fontsize=7,ncol=2); ax.tick_params(axis='x',rotation=35); finish(fig,out,metric+'_conditions')
    if not ep.empty and 'condition' in ep and any(ep.condition.str.startswith('drift')):
        ep=ep.copy(); ep['series']=ep.method+' / '+ep.condition; curves(ep,'episode','throughput_mbps',out,'drift_recovery','series'); curves(ep.dropna(subset=['fusion_weight']),'episode','fusion_weight',out,'drift_fusion','series')
    if not slot.empty:
        slot=slot.copy(); slot['series']=slot.method+' / '+slot.condition; curves(slot,'slot','throughput_mbps',out,'traffic_burst','series'); curves(slot,'slot','queue_mean',out,'traffic_queue','series')
    if not s.empty and 'device' in s:
        for dev,g in s.groupby('device'):
            bar(g,'decision_ms_mean',out,f'latency_mean_{dev}'); bar(g,'decision_ms_max',out,f'latency_max_{dev}')
    stats=read(folder/'statistical_tests.csv')
    if not stats.empty:
        q=stats[(stats.metric=='throughput_mbps') & stats.mean_difference.notna()]
        if len(q):
            fig,ax=plt.subplots(figsize=(7,4)); ax.barh(q.baseline,q.mean_difference); ax.axvline(0,color='black',lw=.8); ax.set_xlabel('Paired mean throughput difference (Mbps)'); finish(fig,out,'paired_differences')
    return out
