"""Shared controller for proposed method, ablations, and comparable baselines."""
import numpy as np
import torch
from torch import nn
from src.models.ddqn import QNetwork,RecurrentQ
from src.models.lstm_predictor import OccupancyLSTM
from src.models.predictive_planner import planning_values
from src.models.adaptive_fusion import AdaptiveFusion
from src.training.prioritized_replay import Replay
from src.baselines.actor_critic import ActorCritic
from src.baselines import ABLATIONS

Q_METHODS={'dqn','ddqn','drqn','predictive_dqn','dyna','hybrid',*ABLATIONS}-{'mb_only'}
POLICY_METHODS={'a2c','ppo','ppo_lagrangian'}
HYBRIDS={'hybrid',*ABLATIONS}

def tensor(x,device,dtype=None): return torch.as_tensor(x,device=device,dtype=dtype)

class Agent:
    def __init__(self,cfg,method,seed,device='cpu'):
        self.c=cfg; self.method=method; self.device=torch.device(device); self.rng=np.random.default_rng(seed+30000)
        self.C=cfg['channels']; self.H=cfg['history']; self.A=self.C*len(cfg['powers_w'])+1; self.F=self.C*self.H+self.C+2
        self.q_features=self.F+(self.C if method=='predictive_dqn' else 0)
        self.safe=(method in HYBRIDS and method!='no_safety') or (cfg['matched_safety'] and method!='no_safety')
        self.has_predictor=method in HYBRIDS or method in ('predictive_dqn','dyna') or self.safe
        self.train_predictor=method in HYBRIDS or method in ('predictive_dqn','dyna')
        self.predictor=OccupancyLSTM(self.C,cfg['lstm_hidden'],cfg['lstm_layers']).to(self.device) if self.has_predictor else None
        self.pred_opt=torch.optim.Adam(self.predictor.parameters(),lr=cfg['lr_predictor']) if self.predictor is not None else None
        self.fusion=AdaptiveFusion(cfg,{'fixed_fusion':'fixed','inverted_fusion':'inverted'}.get(method,'adaptive'))
        self.q=None; self.target=None; self.q_opt=None; self.actor=None; self.actor_opt=None; self.table=None
        if method in Q_METHODS:
            self.q=RecurrentQ(self.C,self.H,self.A,cfg['lstm_hidden']) if method=='drqn' else QNetwork(self.q_features,self.A,cfg['hidden'])
            self.q=self.q.to(self.device)
            self.target=RecurrentQ(self.C,self.H,self.A,cfg['lstm_hidden']) if method=='drqn' else QNetwork(self.q_features,self.A,cfg['hidden'])
            self.target=self.target.to(self.device); self.target.load_state_dict(self.q.state_dict()); self.target.eval()
            self.q_opt=torch.optim.Adam(self.q.parameters(),lr=cfg['lr_q'])
        if method in POLICY_METHODS:
            self.actor=ActorCritic(self.F,self.A,cfg['hidden']).to(self.device); self.actor_opt=torch.optim.Adam(self.actor.parameters(),lr=cfg['lr_policy'])
        if method=='q_learning': self.table=np.zeros((2**self.C,self.A),np.float32)
        self.dual=0.; self.replay=None; self.rollout=[]; self.updates=0; self.slots=0; self.adapting=False; self.last_loss={}
        if self.q is not None or self.train_predictor: self.new_replay(cfg['replay_size'])
    def new_replay(self,n):
        self.replay=Replay(n,self.q_features,self.A,self.C,0. if self.method=='no_per' else self.c['per_alpha'])
    def reset_episode(self): self.rollout=[]
    def epsilon(self,ep):
        c=self.c; return c['epsilon_end']+(c['epsilon_start']-c['epsilon_end'])*max(0.,1-ep/max(1,c['epsilon_episodes']))
    def decay_lr(self,ep):
        c=self.c
        if ep and ep%c['lr_halve_episodes']==0:
            for opt in (self.q_opt,self.pred_opt,self.actor_opt):
                if opt:
                    for g in opt.param_groups: g['lr']*=.5
    def begin_adaptation(self):
        self.adapting=True; self.slots=0; self.rollout=[]
        if self.replay is not None: self.new_replay(self.c['online_buffer'])
        for opt in (self.q_opt,self.pred_opt,self.actor_opt):
            if opt:
                for g in opt.param_groups: g['lr']=self.c['lr_online']
    def _q_index(self,s):
        return ((s[:,(self.H-1)*self.C:self.H*self.C]>.5)*(2**np.arange(self.C))).sum(1).astype(int)
    @torch.no_grad()
    def select(self,env,states,training=False,episode=0,warmstart=False,adapt=False):
        cfg=self.c; method=self.method; raw_forecast=None; forecast=None; prediction=None
        if self.predictor is not None:
            h=tensor(env.history[None],self.device,torch.float32)
            raw_forecast=self.predictor.forecast(h,cfg['horizon']+cfg['observation_delay'])[0].cpu().numpy()
            prediction=raw_forecast[0].copy() # next arriving report (for causal error update)
            forecast=raw_forecast[cfg['observation_delay']:]
        x=states
        if method=='predictive_dqn': x=np.concatenate([states,np.broadcast_to(forecast[0],(env.n,self.C))],axis=1).astype(np.float32)
        mf=self.q(tensor(x,self.device,torch.float32)).cpu().numpy() if self.q is not None else None
        mb=planning_values(env,forecast,cfg) if method in HYBRIDS or method=='dyna' else None
        if method in HYBRIDS:
            if method=='mb_only': scores=mb
            elif method=='mf_only' or warmstart: scores=mf
            else: scores=self.fusion.combine(mf,mb,update=training or adapt)
        elif self.q is not None: scores=mf
        elif method=='q_learning': scores=self.table[self._q_index(x)]
        elif method=='heuristic':
            scores=np.concatenate([env.planner_rates().reshape(env.n,-1),np.zeros((env.n,1))],axis=1)
            idle=np.repeat(env.history[-1]==0,env.P); scores[:,:-1][:,~idle]=-np.inf
        else: scores=None
        logits=values=cvalues=logp=None
        if self.actor is not None:
            st=tensor(x,self.device,torch.float32); z=self.actor.body(st)
            logits=self.actor.actor(z).cpu().numpy(); values=self.actor.critic(z).squeeze(-1).cpu().numpy(); cvalues=self.actor.cost(z).squeeze(-1).cpu().numpy(); logp=np.zeros(env.n,np.float32)
        eps=self.epsilon(episode) if training else 0.
        def choose(i,mask):
            ids=np.flatnonzero(mask)
            if method=='random':
                active=ids[ids!=env.defer]; return self.rng.choice(active if active.size else ids)
            if self.actor is not None:
                valid=logits[i,ids]; probs=np.exp(valid-valid.max()); probs/=probs.sum()
                j=self.rng.choice(len(ids),p=probs.astype(np.float64)/probs.astype(np.float64).sum()) if training or adapt else int(np.argmax(valid))
                logp[i]=np.log(max(float(probs[j]),1e-30)); return ids[j]
            if method not in ('heuristic','mb_only') and training and self.rng.random()<eps: return self.rng.choice(ids)
            return ids[np.argmax(scores[i,ids])]
        actions,masks=env.masks(forecast[0] if forecast is not None else None,choose,self.safe and not warmstart)
        model_r=np.zeros(env.n,np.float32); model_next=x.copy()
        if method=='dyna':
            model_r=planning_values(env,forecast[:1],cfg)[np.arange(env.n),actions]
            h=states[:,:self.C*self.H].reshape(-1,self.H,self.C); model_next[:,:self.C*self.H]=np.concatenate([h[:,1:],np.broadcast_to(prediction,(env.n,1,self.C))],axis=1).reshape(env.n,-1)
        return dict(s=x,a=actions,mask=masks,prediction=prediction,forecast=forecast,weight=(1. if method=='mf_only' else 0. if method=='mb_only' else self.fusion.weight) if method in HYBRIDS else np.nan,model_r=model_r,model_next=model_next,logp=logp,value=values,cvalue=cvalues)
    def feedback(self,decision,label):
        if decision['prediction'] is None: return np.nan
        return self.fusion.update_error(decision['prediction'],label)
    def transition(self,decision,next_decision,reward,info,label,done):
        n=len(reward)
        return dict(s=decision['s'],ns=next_decision['s'],a=decision['a'],r=reward,done=np.full(n,done,np.float32),mask=decision['mask'],next_mask=next_decision['mask'],label=np.broadcast_to(label,(n,self.C)).copy(),cost=info['cost'].astype(np.float32),model_r=decision['model_r'],model_next=decision['model_next'])
    def remember(self,b,episode,train_predictor=True):
        """One update opportunity per network slot, with one transition per SU."""
        self.slots+=1; c=self.c
        if self.table is not None:
            i=self._q_index(b['s']); j=self._q_index(b['ns']); lr=c['lr_online'] if self.adapting else .1
            for k in range(len(i)):
                v=self.table[j[k],b['next_mask'][k]].max(); a=b['a'][k]
                self.table[i[k],a]+=lr*(b['r'][k]+c['gamma']*(1-b['done'][k])*v-self.table[i[k],a])
        if self.replay is None: return
        self.replay.add(b)
        warmup=c['batch_size'] if self.adapting else max(c['batch_size'],c['replay_warmup'])
        interval=c['online_interval'] if self.adapting else c['update_every']
        if len(self.replay)<warmup or self.slots%interval: return
        beta=1. if self.adapting else c['per_beta']+(1-c['per_beta'])*min(1.,episode/max(1,c['train_episodes']-1))
        batch,ids,w=self.replay.sample(c['batch_size'],beta,self.rng)
        self.update_batch(batch,ids,w,train_predictor)
    def update_batch(self,b,ids,weights,train_predictor=True):
        c=self.c; dev=self.device
        s=tensor(b['s'],dev,torch.float32); ns=tensor(b['ns'],dev,torch.float32); a=tensor(b['a'],dev,torch.long)
        done=tensor(b['done'],dev); r=tensor(b['r'],dev); mask=tensor(b['next_mask'],dev,torch.bool); w=tensor(weights,dev)
        errors=None
        if self.q is not None:
            errors=self._td(s,ns,a,r,done,mask,w,double=self.method not in ('dqn','predictive_dqn','dyna'))
            self.last_loss['td_loss']=float((errors**2).mean())
            if self.method=='dyna':
                for _ in range(c['dyna_updates']):
                    self._td(s,tensor(b['model_next'],dev,torch.float32),a,tensor(b['model_r'],dev),done,mask,w,double=False)
        if self.predictor is not None and self.train_predictor and train_predictor:
            h=s[:,:self.C*self.H].reshape(-1,self.H,self.C); label=tensor(b['label'],dev,torch.float32)
            err=(self.predictor(h)-label).square().mean(-1); loss=(err*w).mean()
            self.pred_opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.predictor.parameters(),c['clip_predictor']); self.pred_opt.step(); self.last_loss['prediction_loss']=float(loss.detach().cpu())
            if errors is None: errors=err.detach().cpu().numpy()
        if errors is not None: self.replay.priorities(ids,errors)
    def _td(self,s,ns,a,r,done,mask,w,double):
        c=self.c
        with torch.no_grad():
            target=self.target(ns).masked_fill(~mask,-1e9)
            if double:
                idx=self.q(ns).masked_fill(~mask,-1e9).argmax(1); nxt=target.gather(1,idx[:,None]).squeeze(1)
            else: nxt=target.max(1).values
            y=r+c['gamma']*(1-done)*nxt
        q=self.q(s).gather(1,a[:,None]).squeeze(1); err=y-q; loss=(w*err.square()).mean()
        self.q_opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.q.parameters(),c['clip_q']); self.q_opt.step()
        self.updates+=1
        if self.updates%c['target_interval']==0: self.target.load_state_dict(self.q.state_dict())
        return err.detach().cpu().numpy()
    @torch.no_grad()
    def policy_record(self,decision,ns,reward,info,done):
        if self.actor is None: return
        dev=self.device; z=self.actor.body(tensor(ns,dev,torch.float32)); nv=self.actor.critic(z).squeeze(-1).cpu().numpy(); nc=self.actor.cost(z).squeeze(-1).cpu().numpy()
        self.rollout.append(dict(s=decision['s'],mask=decision['mask'],a=decision['a'],r=reward,cost=info['cost'],done=done,logp=decision['logp'],v=decision['value'],cv=decision['cvalue'],nv=nv,nc=nc))
    def policy_update(self,force=False):
        c=self.c; interval=c['online_interval'] if self.adapting else c['rollout_slots']
        if not self.rollout or (not force and len(self.rollout)<interval): return
        roll=self.rollout; self.rollout=[]; gae=0.; cgae=0.; adv=[]; cadv=[]
        for b in reversed(roll):
            cont=1-float(b['done']); gae=b['r']+c['gamma']*cont*b['nv']-b['v']+c['gamma']*c['gae_lambda']*cont*gae
            cgae=b['cost']+c['gamma']*cont*b['nc']-b['cv']+c['gamma']*c['gae_lambda']*cont*cgae
            adv.append(gae); cadv.append(cgae)
        adv=np.concatenate(adv[::-1]); cadv=np.concatenate(cadv[::-1]); cat=lambda k:np.concatenate([b[k] for b in roll]); dev=self.device
        s=tensor(cat('s'),dev,torch.float32); mask=tensor(cat('mask'),dev,torch.bool); a=tensor(cat('a'),dev,torch.long); old=tensor(cat('logp'),dev,torch.float32)
        ret=tensor(adv+cat('v'),dev,torch.float32); cret=tensor(cadv+cat('cv'),dev,torch.float32)
        if self.method=='ppo_lagrangian':
            self.dual=max(0.,self.dual+c['dual_lr']*(float(cat('cost').mean())-c['cost_limit'])); adv=adv-self.dual*cadv
        adv=tensor((adv-adv.mean())/(adv.std()+1e-8),dev,torch.float32)
        epochs=1 if self.method=='a2c' else c['ppo_epochs']
        for _ in range(epochs):
            for ids in np.array_split(self.rng.permutation(len(a)),max(1,int(np.ceil(len(a)/c['batch_size'])))):
                i=tensor(ids,dev,torch.long); dist,v,cv=self.actor(s[i],mask[i]); logp=dist.log_prob(a[i]); ratio=(logp-old[i]).exp()
                pg=-(logp*adv[i]).mean() if self.method=='a2c' else -torch.minimum(ratio*adv[i],ratio.clamp(1-c['ppo_clip'],1+c['ppo_clip'])*adv[i]).mean()
                loss=pg+.5*(v-ret[i]).square().mean()-c['entropy_coef']*dist.entropy().mean()
                if self.method=='ppo_lagrangian': loss=loss+.5*(cv-cret[i]).square().mean()
                self.actor_opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.actor.parameters(),c['clip_q']); self.actor_opt.step()
                self.last_loss['policy_loss']=float(loss.detach().cpu())
    def state_dict(self):
        d={'method':self.method,'error':self.fusion.error,'mf_stats':self.fusion.mf.state_dict(),'mb_stats':self.fusion.mb.state_dict(),'dual':self.dual,'table':self.table,'updates':self.updates}
        for k in ('q','target','predictor','actor'):
            m=getattr(self,k)
            if m is not None: d[k]=m.state_dict()
        return d
    def load_state_dict(self,d):
        if d['method']!=self.method: raise ValueError('Checkpoint method mismatch')
        self.fusion.error=d['error']; self.fusion.mf.load_state_dict(d['mf_stats']); self.fusion.mb.load_state_dict(d['mb_stats']); self.dual=d['dual']; self.table=d['table']; self.updates=d['updates']
        for k in ('q','target','predictor','actor'):
            if k in d: getattr(self,k).load_state_dict(d[k])
    def parameters_count(self):
        return sum(p.numel() for m in (self.q,self.predictor,self.actor) if m is not None for p in m.parameters())
