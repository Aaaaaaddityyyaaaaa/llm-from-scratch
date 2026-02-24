import torch 
import torch.nn as nn
from gelu import gelu
class feed_foward(nn.Module) :
  def __init__(self  , cfg):
    super().__init__()
    self.layers = nn.Sequential(nn.Linear(cfg["emb_dim"] , 4*cfg["emb_dim"]) ,
                                 gelu() , 
                                 nn.Linear(4*cfg["emb_dim"],cfg["emb_dim"]))

  def forward(self , x) :
    return self.layers(x)