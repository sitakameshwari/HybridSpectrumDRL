"""Slot simulator. Decisions precede transmission and reveal only past occupancy reports."""
from collections import deque
import numpy as np
from src.config import scenario_values
from .occupancy import transition,sense
from .channel_model import dbm_to_w,path_gain,fading,rate_mbps
from .traffic_model import arrivals,admit,service
from .interference import aggregate_pu
from .safety_mask import safe_mask

class CRNEnvironment:
    def __init__(self,cfg,seed):
        self.c=cfg; self.seed=seed; self.rng=np.random.default_rng(seed)
        self.n,self.p01,self.p10=scenario_values(cfg)
        self.C=cfg['channels']; self.H=cfg['history']; self.powers=np.asarray(cfg['powers_w']); self.P=len(self.powers)
        self.A=self.C*self.P+1; self.defer=self.A-1
        self.noise=float(dbm_to_w(cfg['noise_dbm'])); self.limit=float(dbm_to_w(cfg['interference_dbm']))
        # Geometry fixed for a seed; independent uniform transmitter/receiver placements.
        pos=self.rng.uniform(0,cfg['area_m'],(2*self.n+2*self.C,2))
        st,sr,pt,pr=np.split(pos,[self.n,2*self.n,2*self.n+self.C])
        self.base_su=path_gain(st,sr,cfg); self.base_sp=path_gain(st,pr,cfg); self.base_ps=path_gain(pt,sr,cfg)
        self.reset()
    def _draw_gains(self):
        # ss[transmitting SU, receiving SU, channel]; sp[SU, PU channel]; ps[SU, channel]
        c=self.c; r=self.rng
        ss=self.base_su[:,:,None]*fading((self.n,self.n,self.C),c,r)
        sp=self.base_sp*fading((self.n,self.C),c,r)
        ps=self.base_ps.T*fading((self.n,self.C),c,r)
        return ss,sp,ps
    def _channel_reports(self):
        self.true_gains=self._draw_gains(); self.gains_queue.append(self.true_gains)
        self.est_ss,self.est_sp,self.est_ps=self.gains_queue[0]
        # Estimation errors applied to SINR/desired-link estimate, not hidden occupancy.
        self.est_gain=self.est_ss[np.arange(self.n),np.arange(self.n),:]*10**(self.rng.normal(0,self.c['sinr_error_db'],(self.n,self.C))/10)
    def reset(self,p01=None,p10=None):
        if p01 is not None: self.p01=p01
        if p10 is not None: self.p10=p10
        self.t=0; self.queue=np.zeros(self.n,np.int64); self.prev_channel=np.full(self.n,-1,int); self.prev_power=np.zeros(self.n); self.prev_collision=np.zeros(self.n,np.float32)
        x=(self.rng.random(self.C)<self.p01/(self.p01+self.p10)).astype(np.float32)
        delay=self.c['observation_delay']; self.report_queue=deque(maxlen=delay+1)
        hist=[]
        for _ in range(self.H+delay):
            self.report_queue.append(sense(x,self.c['miss_detection'],self.c['false_alarm'],self.rng)); hist.append(self.report_queue[0].copy())
            x=transition(x,self.p01,self.p10,self.rng)
        self.history=np.asarray(hist[-self.H:],np.float32); self.occupancy=x
        self.gains_queue=deque(maxlen=self.c['csi_delay']+1)
        # Fill delays with pre-episode gain draws, not current hidden CSI.
        for _ in range(self.c['csi_delay']): self.gains_queue.append(self._draw_gains())
        self._channel_reports()
        self._add_arrivals(self.c['arrival_rate']); return self.states()
    def _add_arrivals(self,rate):
        self.incoming=arrivals(self.n,rate,self.t,self.c,self.rng)
        self.queue,self.dropped=admit(self.queue,self.incoming,self.c['queue_capacity'])
    def estimated_interference(self):
        # Current CSI reports, last observed occupancy, and previous SU allocations.
        pu=self.est_ps*self.c['pu_power_w']*self.history[-1][None,:]
        other=np.zeros((self.n,self.C))
        for j,ch in enumerate(self.prev_channel):
            if ch>=0:
                other[:,ch]+=self.prev_power[j]*self.est_ss[j,:,ch]
                other[j,ch]-=self.prev_power[j]*self.est_ss[j,j,ch]
        return pu,np.maximum(other,0)
    def states(self):
        pu,other=self.estimated_interference()
        sinr=self.est_gain/(self.noise+pu+other)
        # Reference-power SINR dB clipped and scaled to [-1,1]; queue to [0,1].
        db=np.clip(10*np.log10(np.maximum(sinr,1e-12)),-40,40)/40
        return np.concatenate([np.broadcast_to(self.history.reshape(1,-1),(self.n,self.H*self.C)),db,self.queue[:,None]/self.c['queue_capacity'],self.prev_collision[:,None]],axis=1).astype(np.float32)
    def planner_rates(self):
        pu,other=self.estimated_interference()
        return rate_mbps(self.est_gain[:,:,None]*self.powers[None,None,:]/(self.noise+pu[:,:,None]+other[:,:,None]),self.c['bandwidth_hz'])
    def masks(self,forecast,score_selector,enabled):
        """Sequential centralized allocation. Selector receives user index and feasible mask."""
        used=np.zeros(self.C); actions=np.empty(self.n,np.int64); masks=np.empty((self.n,self.A),bool)
        # Fixed ordered sweep matches manuscript; not a simultaneous joint action.
        for i in range(self.n):
            m=safe_mask(self.est_sp[i],used,forecast,self.powers,self.c['interference_dbm'],self.c['margin_db']) if enabled else np.ones(self.A,bool)
            if self.queue[i]==0: m[:-1]=False
            a=int(score_selector(i,m))
            if a<0 or a>=self.A or not m[a]: raise RuntimeError('Policy selected masked action')
            if a!=self.defer:
                ch,p=divmod(a,self.P); used[ch]+=self.powers[p]*self.est_sp[i,ch]
            actions[i]=a; masks[i]=m
        return actions,masks
    def step(self,actions,next_arrival_rate=None):
        actions=np.asarray(actions,int)
        if actions.shape!=(self.n,) or np.any(actions<0) or np.any(actions>=self.A): raise ValueError('Invalid actions')
        active=(actions!=self.defer)&(self.queue>0)
        ch=np.where(active,actions//self.P,-1); p=np.where(active,self.powers[actions%self.P],0.)
        ss,sp,ps=self.true_gains; actual_pu=aggregate_pu(ch,p,sp,self.C); violation=actual_pu>self.limit
        collision=np.zeros(self.n,bool); sinr=np.zeros(self.n); cost=np.zeros(self.n); switch=np.zeros(self.n,bool)
        for i in np.flatnonzero(active):
            k=ch[i]; others=(ch==k)&(np.arange(self.n)!=i)
            denom=self.noise+self.occupancy[k]*self.c['pu_power_w']*ps[i,k]+np.sum(p[others]*ss[others,i,k])
            sinr[i]=p[i]*ss[i,i,k]/denom; collision[i]=bool(self.occupancy[k]); cost[i]=violation[k]
            switch[i]=self.prev_channel[i]>=0 and self.prev_channel[i]!=k
        rate=rate_mbps(sinr,self.c['bandwidth_hz']); ok=active & ~collision & (sinr>=10**(self.c['sinr_threshold_db']/10))
        served=service(self.queue,rate,ok,self.c); throughput=served*8*self.c['packet_bytes']/self.c['slot_seconds']/1e6
        a,b,m,d=self.c['reward_weights']; normalized=np.clip(throughput/self.c['rate_ref_mbps'],0,1); reward=a*normalized-b*collision-m*p/self.powers.max()-d*switch
        idle=(self.occupancy==0); used_idle=np.unique(ch[ok & (served>0)])
        info=dict(throughput=throughput,normalized_throughput=normalized,collision=collision,violation=bool(violation.any()),cost=cost,power=p+self.c['circuit_power_w'],tx_power=p,switch=switch,reward=reward,served=served,arrivals=self.incoming.copy(),dropped=self.dropped.copy(),idle_channels=int(idle.sum()),used_idle_channels=len(used_idle),busy=self.occupancy.copy(),active=active,aggregate_interference_w=actual_pu.copy(),queue_before=self.queue.copy())
        self.queue-=served; self.prev_channel=np.where(active,ch,self.prev_channel); self.prev_power=p; self.prev_collision=collision.astype(np.float32)
        # Report outcome of the completed transmission slot, then advance hidden occupancy.
        self.report_queue.append(sense(self.occupancy,self.c['miss_detection'],self.c['false_alarm'],self.rng))
        self.history=np.concatenate([self.history[1:],self.report_queue[0][None,:]],axis=0)
        self.occupancy=transition(self.occupancy,self.p01,self.p10,self.rng)
        self.t+=1; self._channel_reports(); self._add_arrivals(self.c['arrival_rate'] if next_arrival_rate is None else next_arrival_rate)
        return self.states(),reward.astype(np.float32),info
