import numpy as np

class RunningStats:
    def __init__(self): self.n=0; self.mean=0.; self.m2=0.
    def update(self,x):
        x=np.asarray(x,dtype=np.float64); n=x.size; mean=float(x.mean()); m2=float(((x-mean)**2).sum()); delta=mean-self.mean
        self.m2+=m2+delta**2*self.n*n/(self.n+n); self.mean+=delta*n/(self.n+n); self.n+=n
    def standardize(self,x):
        if not self.n: return x
        return (x-self.mean)/max(np.sqrt(self.m2/self.n),1e-6)
    def state_dict(self): return vars(self).copy()
    def load_state_dict(self,d): self.__dict__.update(d)

class AdaptiveFusion:
    def __init__(self,cfg,mode='adaptive'):
        self.c=cfg; self.mode=mode; self.error=cfg['error_scale']; self.mf=RunningStats(); self.mb=RunningStats()
    @property
    def weight(self):
        if self.mode=='fixed': return self.c['fixed_lambda']
        w=self.error/(self.error+self.c['error_scale'])
        if self.mode=='inverted': w=1-w
        return float(np.clip(w,self.c['lambda_min'],self.c['lambda_max']))
    def update_error(self,prediction,label):
        e=float(np.mean((np.asarray(prediction)-np.asarray(label))**2)); r=self.c['error_smoothing']
        self.error=r*self.error+(1-r)*e; return e
    def combine(self,mf,mb,update=False):
        if update: self.mf.update(mf); self.mb.update(mb)
        return self.weight*self.mf.standardize(mf)+(1-self.weight)*self.mb.standardize(mb)
