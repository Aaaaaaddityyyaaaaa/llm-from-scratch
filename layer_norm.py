import torch
import torch.nn as nn


class layer_norm_v1(nn.Module) :
  def __init__(self , cfg ) :
    super().__init__()  
    self.const = 1e-5
    self.scale = nn.Parameter(torch.ones( cfg["emb_dim"] ))
    self.shift = nn.Parameter(torch.zeros( cfg["emb_dim"]))
  def forward(self , x) :
    mean = x.mean(dim=-1 , keepdim = True)
    variance = x.var(dim=-1 , keepdim = True , unbiased=False)
    normalized = (x-mean)/torch.sqrt(variance+self.const)
    return self.scale*normalized + self.shift

