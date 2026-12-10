"""Ring storage and sum tree: O(log N) priority operations; no O(N) sampling."""
import numpy as np

class Replay:
    def __init__(self,capacity,features,actions,channels,alpha=.6):
        self.capacity=int(capacity); self.size=0; self.pos=0; self.alpha=alpha; self.max_priority=1.
        self.leaves=1<<(self.capacity-1).bit_length(); self.tree=np.zeros(2*self.leaves,np.float64)
        spec={'s':((features,),np.float32),'ns':((features,),np.float32),'a':((),np.int64),'r':((),np.float32),'done':((),np.float32),'mask':((actions,),bool),'next_mask':((actions,),bool),'label':((channels,),np.float32),'cost':((),np.float32),'model_r':((),np.float32),'model_next':((features,),np.float32)}
        self.data={k:np.empty((self.capacity,)+shape,dtype=dtype) for k,(shape,dtype) in spec.items()}
    def __len__(self): return self.size
    def _set(self,ids,values):
        # Consolidate duplicate indices: last assignment wins, then recompute affected parents.
        idx=np.asarray(ids,int); vals=np.asarray(values,float); rev=np.unique(idx[::-1],return_index=True)[1]; keep=len(idx)-1-rev
        p=idx[keep]+self.leaves; self.tree[p]=vals[keep]
        while np.any(p>1):
            p=np.unique(p//2); self.tree[p]=self.tree[2*p]+self.tree[2*p+1]
    def add(self,b):
        n=len(b['a']); ids=(self.pos+np.arange(n))%self.capacity
        if n>self.capacity: raise ValueError('Batch exceeds capacity')
        for k,v in self.data.items(): v[ids]=b[k]
        self._set(ids,np.full(n,self.max_priority**self.alpha)); self.pos=(self.pos+n)%self.capacity; self.size=min(self.capacity,self.size+n)
    def sample(self,n,beta,rng):
        if self.size<n: raise ValueError('Insufficient replay')
        total=self.tree[1]; u=(np.arange(n)+rng.random(n))*total/n; idx=np.ones(n,int)
        while idx[0]<self.leaves:
            left=2*idx; go=u>=self.tree[left]; u=u-np.where(go,self.tree[left],0); idx=left+go
        ids=idx-self.leaves; probs=self.tree[idx]/total; w=(self.size*probs)**(-beta); w/=w.max()
        return {k:v[ids] for k,v in self.data.items()},ids,w.astype(np.float32)
    def priorities(self,ids,errors):
        p=np.abs(errors)+1e-5; self.max_priority=max(self.max_priority,float(p.max())); self._set(ids,p**self.alpha)
    def state_dict(self):
        return {'size':self.size,'pos':self.pos,'max_priority':self.max_priority,'tree':self.tree.copy(),'data':{k:v[:self.size].copy() for k,v in self.data.items()}}
    def load_state_dict(self,s):
        self.size=s['size']; self.pos=s['pos']; self.max_priority=s['max_priority']; self.tree[:]=s['tree']
        for k,v in s['data'].items(): self.data[k][:self.size]=v
