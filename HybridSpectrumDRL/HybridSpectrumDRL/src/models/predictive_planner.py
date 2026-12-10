import numpy as np

def planning_values(env,forecast,cfg):
    """Eq. 18a–c: repeated action, fixed latest link estimates, discounted rewards."""
    a,b,m,d=cfg['reward_weights']; rates=np.clip(env.planner_rates()/cfg['rate_ref_mbps'],0,1)
    power=env.powers/env.powers.max()
    switching=(env.prev_channel[:,None]>=0)&(env.prev_channel[:,None]!=np.arange(env.C)[None,:])
    values=np.zeros_like(rates)
    for k,busy in enumerate(forecast):
        r=a*(1-busy[None,:,None])*rates-b*busy[None,:,None]-m*power[None,None,:]-d*switching[:,:,None]
        values+=cfg['gamma']**k*r
    return np.concatenate([values.reshape(env.n,-1),np.zeros((env.n,1))],axis=1).astype(np.float32)
