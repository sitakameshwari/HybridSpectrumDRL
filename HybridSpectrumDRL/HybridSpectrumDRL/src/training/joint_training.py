import time
import numpy as np
import torch
from src.evaluation.metrics import Metrics

def sync(device):
    if torch.device(device).type=='cuda': torch.cuda.synchronize(device)

def episode(env,agent,slots,ep=0,train=False,adapt=False,warmstart=False,trace=False,burst=False,measure_latency=False):
    agent.reset_episode(); metrics=Metrics(env.n); records=[]; pending=None; states=env.states()
    c=agent.c; learn=train or adapt
    for t in range(slots):
        if measure_latency: sync(agent.device); start=time.perf_counter_ns()
        decision=agent.select(env,states,training=train,episode=ep,warmstart=warmstart,adapt=adapt)
        if measure_latency: sync(agent.device); lat=(time.perf_counter_ns()-start)/1e6
        else: lat=None
        if pending is not None:
            prev,r,info,label=pending; b=agent.transition(prev,decision,r,info,label,False); agent.remember(b,ep,train_predictor=not warmstart)
        next_rate=None
        if burst:
            next_rate=c['arrival_rate']*(2 if c['burst_start']<=t+1<c['burst_end'] else 1)
        ns,r,info=env.step(decision['a'],next_rate); done=t==slots-1
        label=env.history[-1].copy(); err=agent.feedback(decision,label); metrics.add(info,err,decision['weight'],lat)
        if trace:
            row={'slot':t,'throughput_mbps':float(info['throughput'].mean()),'interference_probability':float(info['collision'].mean()),'violation_probability':float(info['violation']),'fusion_weight':decision['weight'],'prediction_mse':err,'queue_mean':float(info['queue_before'].mean()),'arrivals_mean':float(info['arrivals'].mean()),'power_w':float(info['power'].mean())}
            for j,x in enumerate(info['busy']): row[f'busy_{j}']=float(x)
            if decision['forecast'] is not None:
                for j,x in enumerate(decision['forecast'][0]): row[f'pred_{j}']=float(x)
            records.append(row)
        if learn:
            if agent.actor is not None:
                agent.policy_record(decision,ns,r,info,done); agent.policy_update(force=done)
            elif agent.replay is not None or agent.table is not None:
                if done:
                    # Terminal transitions do not bootstrap; no artificial next allocation.
                    nx=ns if agent.q_features==agent.F else np.concatenate([ns,np.zeros((env.n,agent.C),np.float32)],axis=1)
                    terminal={'s':nx,'mask':np.broadcast_to(np.arange(agent.A)==agent.A-1,(env.n,agent.A))}
                    agent.remember(agent.transition(decision,terminal,r,info,label,True),ep,train_predictor=not warmstart); pending=None
                else: pending=(decision,r,info,label)
        states=ns
    return metrics.result(),records
