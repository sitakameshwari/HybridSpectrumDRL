import numpy as np
from .channel_model import dbm_to_w

def safe_mask(pu_gain,scheduled,forecast,powers,limit_dbm,margin_db):
    candidate=scheduled[:,None]+pu_gain[:,None]*np.asarray(powers)[None,:]
    valid=(candidate<=dbm_to_w(limit_dbm-margin_db)) & (forecast[:,None]<=.5)
    return np.r_[valid.reshape(-1),True].astype(bool)
