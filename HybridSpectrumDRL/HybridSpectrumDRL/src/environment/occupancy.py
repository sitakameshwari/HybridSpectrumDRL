import numpy as np

def transition(x,p01,p10,rng):
    u=rng.random(x.shape)
    return np.where(x==0,u<p01,u>=p10).astype(np.float32)

def generate_trace(n,channels,p01,p10,seed):
    rng=np.random.default_rng(seed)
    trace=np.empty((n,channels),np.float32)
    trace[0]=rng.random(channels)<p01/(p01+p10)
    for i in range(1,n): trace[i]=transition(trace[i-1],p01,p10,rng)
    return trace

def sense(x,md,fa,rng):
    u=rng.random(x.shape)
    return np.where(x==1,u>=md,u<fa).astype(np.float32)
