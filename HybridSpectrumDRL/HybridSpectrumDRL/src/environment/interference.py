import numpy as np

def aggregate_pu(channels,powers,gains,n_channels):
    # gains[user, channel] to the corresponding protected PU receiver.
    out=np.zeros(n_channels,float)
    ids=np.flatnonzero(channels>=0)
    np.add.at(out,channels[ids],powers[ids]*gains[ids,channels[ids]])
    return out
