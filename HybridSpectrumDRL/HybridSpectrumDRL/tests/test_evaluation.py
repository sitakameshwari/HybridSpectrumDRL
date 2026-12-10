import numpy as np
import pandas as pd
from src.evaluation.metrics import convergence,recovery
from src.evaluation.statistical_tests import holm,paired_tests,summary_table
from src.evaluation.benchmark import ExperimentRunner
from src.config import config

def test_statistics():
    assert np.allclose(holm([.01,.04,.03]),[.03,.06,.06]); d=pd.DataFrame({'method':['hybrid']*3+['dqn']*3,'seed':[0,1,2]*2,'throughput_mbps':[2,3,4,1,1,2]})
    t=paired_tests(d); assert t.iloc[0].n==3 and np.isfinite(t.iloc[0].t_p); assert summary_table(d).iloc[0]['n']==3
    assert convergence([1,1,1,1],2,2)==3; assert recovery([2,2,0,2,2],2,2)==3; assert np.isnan(recovery([2,2,0,0],2,2))

def test_checkpoint_and_end_to_end(tmp_path):
    c=config(override={'train_episodes':2,'warmstart_episodes':0,'slots':5,'test_episodes':1,'pretrain_slots':64,'pretrain_epochs':1,'pretrain_batch':16,'batch_size':8,'replay_warmup':8,'replay_size':64,'online_buffer':32})
    r=ExperimentRunner(c,tmp_path,'cpu'); folder=r.benchmark(['hybrid','random'],[0]); assert (folder/'summary.csv').exists(); assert (folder/'statistical_tests.csv').exists()
    ck=r.checkpoint('hybrid',0); a,d=r.load('hybrid',0,ck); assert d['parameters']==a.parameters_count(); r.resume=True; ck2,_,_=r.train('hybrid',0); assert ck==ck2
