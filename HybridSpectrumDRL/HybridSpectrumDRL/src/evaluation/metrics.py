import numpy as np

class Metrics:
    def __init__(self,n):
        self.n=n; self.slots=0; self.throughput=np.zeros(n); self.normalized_throughput=0.; self.power=0.; self.tx_power=0.; self.collision=0; self.violation=0; self.switch=0; self.reward=0.; self.active=0; self.idle=0; self.used_idle=0; self.arrivals=0; self.dropped=0; self.err=[]; self.weights=[]; self.lat=[]
    def add(self,info,error,weight,latency=None):
        self.slots+=1; self.throughput+=info['throughput']; self.normalized_throughput+=info['normalized_throughput'].sum(); self.power+=info['power'].sum(); self.tx_power+=info['tx_power'].sum(); self.collision+=info['collision'].sum(); self.violation+=int(info['violation']); self.switch+=info['switch'].sum(); self.reward+=info['reward'].sum(); self.active+=info['active'].sum(); self.idle+=info['idle_channels']; self.used_idle+=info['used_idle_channels']; self.arrivals+=info['arrivals'].sum(); self.dropped+=info['dropped'].sum()
        if np.isfinite(error): self.err.append(error)
        if np.isfinite(weight): self.weights.append(weight)
        if latency is not None: self.lat.append(latency)
    def result(self):
        denom=self.n*max(1,self.slots); rate=self.throughput/max(1,self.slots); total=rate.sum(); ss=np.square(rate).sum()
        out=dict(throughput_mbps=rate.mean(),aggregate_mbps=total,normalized_throughput=self.normalized_throughput/denom,interference_probability=self.collision/denom,collision_given_transmission=self.collision/max(1,self.active),violation_probability=self.violation/max(1,self.slots),power_w=self.power/denom,tx_power_w=self.tx_power/denom,energy_efficiency_bits_j=self.throughput.sum()*1e6/max(self.power,1e-12),fairness=total**2/(self.n*ss) if ss>0 else 0.,spectrum_utilization=self.used_idle/max(1,self.idle),switch_rate=self.switch/denom,average_reward=self.reward/denom,drop_fraction=self.dropped/max(1,self.arrivals),prediction_mse=np.mean(self.err) if self.err else np.nan,fusion_weight=np.mean(self.weights) if self.weights else np.nan)
        out.update({f'su_rate_{i}':float(v) for i,v in enumerate(rate)})
        if self.lat: out.update(decision_ms_mean=np.mean(self.lat),decision_ms_p95=np.percentile(self.lat,95),decision_ms_max=max(self.lat))
        return {k:float(v) for k,v in out.items()}

def convergence(values,window=20,hold=10,fraction=.95):
    x=np.asarray(values,float)
    if len(x)<window+hold-1: return np.nan
    target=fraction*np.mean(x[-min(50,len(x)):]); rolling=np.convolve(x,np.ones(window)/window,mode='valid')
    if target<=0: return np.nan
    for i in range(len(rolling)-hold+1):
        if np.all(rolling[i:i+hold]>=target): return float(i+window+hold-1)
    return np.nan

def recovery(values,shift,window=10,fraction=.90):
    x=np.asarray(values,float)
    if shift<1 or shift>=len(x): return np.nan
    target=fraction*np.mean(x[max(0,shift-window):shift]); post=x[shift:]
    if target<=0 or len(post)<window: return np.nan
    for i in range(len(post)-window+1):
        if np.mean(post[i:i+window])>=target: return float(i+window)
    return np.nan
