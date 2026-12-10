import torch
from torch import nn

class QNetwork(nn.Module):
    def __init__(self,features,actions,hidden=256):
        super().__init__(); self.net=nn.Sequential(nn.Linear(features,hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,actions))
    def forward(self,x): return self.net(x)

class RecurrentQ(nn.Module):
    """DRQN over the fixed observation window, plus current contextual features."""
    def __init__(self,channels,history,actions,hidden=128):
        super().__init__(); self.C=channels; self.H=history
        self.lstm=nn.LSTM(channels,hidden,batch_first=True)
        self.head=nn.Sequential(nn.Linear(hidden+channels+2,hidden),nn.ReLU(),nn.Linear(hidden,actions))
    def forward(self,x):
        out,_=self.lstm(x[:,:self.C*self.H].reshape(-1,self.H,self.C))
        return self.head(torch.cat([out[:,-1],x[:,self.C*self.H:]],dim=-1))
