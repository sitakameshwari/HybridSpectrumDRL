import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from src.environment.occupancy import generate_trace
from src.config import scenario_values

class OccupancyLSTM(nn.Module):
    def __init__(self,channels=6,hidden=128,layers=2):
        super().__init__(); self.lstm=nn.LSTM(channels,hidden,num_layers=layers,batch_first=True); self.head=nn.Linear(hidden,channels)
    def forward(self,x):
        z,_=self.lstm(x); return self.head(z[:,-1]).sigmoid()
    def forecast(self,x,k):
        preds=[]
        for _ in range(k):
            p=self(x); preds.append(p); x=torch.cat([x[:,1:],p[:,None]],dim=1)
        return torch.stack(preds,dim=1)

def windows(trace,h):
    # Chronological windows; no random split of overlapping examples.
    x=np.lib.stride_tricks.sliding_window_view(trace,h,axis=0)[:-1].transpose(0,2,1).copy()
    return x,trace[h:].copy()

def pretrain(model,cfg,seed,device):
    _,p01,p10=scenario_values(cfg); n=cfg['pretrain_slots']; h=cfg['history']
    tr=generate_trace(n,cfg['channels'],p01,p10,seed+10000)
    val=generate_trace(max(h+1,n//10),cfg['channels'],p01,p10,cfg['validation_seed']+20000)
    x,y=windows(tr,h); vx,vy=windows(val,h)
    loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),batch_size=cfg['pretrain_batch'],shuffle=True,generator=torch.Generator().manual_seed(seed+1234))
    opt=torch.optim.Adam(model.parameters(),lr=cfg['lr_predictor']); logs=[]
    model.train()
    for epoch in range(cfg['pretrain_epochs']):
        total=0.; count=0
        for a,b in loader:
            a,b=a.to(device),b.to(device); loss=nn.functional.mse_loss(model(a),b)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),cfg['clip_predictor']); opt.step()
            total+=loss.item()*len(a); count+=len(a)
        with torch.no_grad():
            errors=[]
            for a,b in DataLoader(TensorDataset(torch.from_numpy(vx),torch.from_numpy(vy)),batch_size=cfg['pretrain_batch']):
                errors.append(((model(a.to(device))-b.to(device))**2).sum().item())
        logs.append({'epoch':epoch+1,'train_mse':total/count,'validation_mse':sum(errors)/vy.size})
    return logs
