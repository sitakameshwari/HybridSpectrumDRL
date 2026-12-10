import torch
from torch import nn

class ActorCritic(nn.Module):
    def __init__(self,features,actions,hidden=256):
        super().__init__(); self.body=nn.Sequential(nn.Linear(features,hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU()); self.actor=nn.Linear(hidden,actions); self.critic=nn.Linear(hidden,1); self.cost=nn.Linear(hidden,1)
    def forward(self,s,mask):
        z=self.body(s); logits=self.actor(z).masked_fill(~mask,-1e9)
        return torch.distributions.Categorical(logits=logits),self.critic(z).squeeze(-1),self.cost(z).squeeze(-1)
