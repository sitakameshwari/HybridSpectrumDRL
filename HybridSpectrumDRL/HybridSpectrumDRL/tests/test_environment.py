import numpy as np
from src.config import config
from src.environment.occupancy import generate_trace
from src.environment.channel_model import dbm_to_w,w_to_dbm
from src.environment.crn_environment import CRNEnvironment
from src.environment.interference import aggregate_pu
from src.environment.safety_mask import safe_mask

def test_markov():
    x=generate_trace(40000,6,.06,.14,9); assert abs(x.mean()-.3)<.015
    assert abs(x[1:][x[:-1]==0].mean()-.06)<.005

def test_units_aggregate():
    assert np.isclose(dbm_to_w(-90),1e-12); assert np.isclose(w_to_dbm(1e-12),-90)
    g=np.array([[2e-13,0],[3e-13,0]]); a=aggregate_pu(np.array([0,0]),np.ones(2),g,2); assert np.allclose(a,[5e-13,0],atol=1e-20)

def test_safety_aggregate():
    m=safe_mask(np.array([4e-13,1e-13]),np.array([4e-13,0]),np.array([.2,.7]),[.5,1.],-90,3)
    assert not m[:-1].any() and m[-1]
    m=safe_mask(np.array([4e-13,1e-13]),np.zeros(2),np.array([.2,.7]),[.5,1.],-90,3)
    assert m.tolist()==[True,True,False,False,True]

def test_shapes_and_queue():
    c=config(); e=CRNEnvironment(c,1); assert e.states().shape==(6,56) and e.A==25
    for _ in range(20):
        _,_,info=e.step(np.arange(e.n)%e.A)
        assert np.all(info['served']<=info['queue_before']); assert np.all(e.queue<=c['queue_capacity']); assert np.all(e.queue>=0)
        assert np.array_equal(e.queue,info['queue_before']-info['served']+e.incoming-e.dropped)
        assert np.all(info['throughput']>=0); assert np.all(info['served'][info['collision']]==0)

def test_common_random_numbers_and_causality():
    c=config(); a=CRNEnvironment(c,8); b=CRNEnvironment(c,8)
    a.reset(); b.reset(); s=a.states().copy(); a.occupancy=1-a.occupancy
    assert np.array_equal(s,a.states())
    a.occupancy=1-a.occupancy
    for _ in range(12):
        _,_,x=a.step(np.full(a.n,a.defer)); _,_,y=b.step(np.zeros(b.n,int)); assert np.array_equal(x['busy'],y['busy']); assert np.array_equal(x['arrivals'],y['arrivals']); assert np.array_equal(a.true_gains[1],b.true_gains[1])

def test_delayed_report():
    c=config(override={'observation_delay':1,'csi_delay':2}); e=CRNEnvironment(c,1); old=e.report_queue[-1].copy(); e.step(np.full(e.n,e.defer)); assert np.array_equal(e.history[-1],old); assert e.est_sp is e.gains_queue[0][1]
