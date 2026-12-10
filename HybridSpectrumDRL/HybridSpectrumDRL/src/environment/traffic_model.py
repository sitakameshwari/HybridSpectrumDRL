import numpy as np

def arrivals(n,rate,t,c,rng):
    # Always draw Poisson variates; periodic is a separate configurable workload.
    draw=rng.poisson(rate,size=n)
    if c['periodic_traffic']:
        return np.full(n,round(rate*c['periodic_interval']) if t%c['periodic_interval']==0 else 0,dtype=int)
    return draw

def admit(queue,incoming,capacity):
    total=queue+incoming
    return np.minimum(total,capacity),np.maximum(total-capacity,0)

def service(queue,rate_mbps,successful,c):
    bits_per_packet=8*c['packet_bytes']
    possible=np.floor(rate_mbps*1e6*c['slot_seconds']/bits_per_packet).astype(np.int64)
    return np.minimum(queue,np.where(successful,possible,0))
