import torch
import numpy as np
from src.config import config,seed_everything
from src.models.ddqn import QNetwork
from src.models.lstm_predictor import OccupancyLSTM,windows
from src.models.adaptive_fusion import AdaptiveFusion,RunningStats
from src.models.predictive_planner import planning_values
from src.environment.crn_environment import CRNEnvironment
from src.training.prioritized_replay import Replay
from src.models.hybrid_agent import Agent
from src.training.joint_training import episode
from src.baselines import METHODS

def test_architectures():
    seed_everything(0); q=QNetwork(56,25); l=OccupancyLSTM(); assert sum(p.numel() for p in q.parameters())==86809; assert sum(p.numel() for p in l.parameters())==202502
    assert q(torch.zeros(3,56)).shape==(3,25); p=l.forecast(torch.zeros(2,8,6),3); assert p.shape==(2,3,6); assert ((p>=0)&(p<=1)).all()
    x=np.arange(60).reshape(10,6); w,y=windows(x,8); assert w.shape==(2,8,6); assert np.array_equal(w[0],x[:8]); assert np.array_equal(y[0],x[8])

def test_fusion():
    c=config(); f=AdaptiveFusion(c); w=[]
    for e in (0,.01,.1,.3,.9,1.): f.error=e; w.append(f.weight)
    assert np.all(np.diff(w)>=0); assert w[0]==.1 and w[-1]==.9
    f.error=.1; assert np.isclose(f.weight,.5); assert f.update_error(np.zeros(6),np.ones(6))==1
    stats=RunningStats(); stats.update([1,2]); stats.update([3,4]); assert np.isclose(stats.mean,2.5); assert np.isclose(stats.standardize(np.array([1,2,3,4])).std(),1)

def test_planner():
    c=config(); e=CRNEnvironment(c,0); idle=planning_values(e,np.zeros((3,6)),c); busy=planning_values(e,np.ones((3,6)),c)
    assert idle.shape==(6,25); assert np.all(idle[:,:-1]>busy[:,:-1]); assert np.all(idle[:,-1]==0)

def test_replay():
    r=Replay(17,4,3,2); rng=np.random.default_rng(0)
    b={k:np.ones((5,)+v.shape[1:],dtype=v.dtype) for k,v in r.data.items()}; r.add(b); r.add(b); r.add(b); r.add(b); assert len(r)==17
    x,ids,w=r.sample(10,.4,rng); assert np.all(ids<17); assert np.all(w<=1); r.priorities(ids,np.arange(10)+1); assert np.isclose(r.tree[1],r.tree[r.leaves:].sum())
    new=Replay(17,4,3,2); new.load_state_dict(r.state_dict()); assert np.array_equal(new.tree,r.tree)

def test_all_methods_smoke():
    c=config(override={'batch_size':8,'replay_warmup':8,'online_interval':2,'rollout_slots':2,'ppo_epochs':1,'target_interval':2,'replay_size':64,'online_buffer':32})
    for method in METHODS:
        seed_everything(0); a=Agent(c,method,0); e=CRNEnvironment(c,0); m,_=episode(e,a,5,train=True)
        assert np.isfinite(m['throughput_mbps']); assert 0<=m['violation_probability']<=1
        if a.q is not None: assert a.updates>0
        if a.actor is not None: assert 'policy_loss' in a.last_loss
        if a.train_predictor: assert 'prediction_loss' in a.last_loss
        a.begin_adaptation(); e.reset(); m,_=episode(e,a,5,adapt=True); assert np.isfinite(m['average_reward'])
