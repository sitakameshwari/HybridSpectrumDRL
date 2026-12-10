import numpy as np

def dbm_to_w(dbm): return 10.0**((np.asarray(dbm)-30.0)/10.0)
def w_to_dbm(w): return 10*np.log10(np.maximum(w,1e-300))+30

def path_gain(tx,rx,c):
    d=np.maximum(np.linalg.norm(tx[:,None,:]-rx[None,:,:],axis=-1),1.0)
    return 10**(c['path_loss_db']/10)*d**(-c['path_exponent'])

def fading(shape,c,rng):
    # Draw both Gaussian components for common random number alignment across fading modes.
    a=rng.standard_normal(shape); b=rng.standard_normal(shape)
    k=10**(c['rician_k_db']/10) if c['fading']=='rician' else 0.
    return ((a+np.sqrt(2*k))**2+b*b)/(2*(1+k))

def rate_mbps(sinr,bw): return bw*np.log2(1+np.maximum(sinr,0))/1e6
