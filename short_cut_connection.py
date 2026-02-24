import torch
import torch.nn as nn
from gelu import gelu
class shortcut_connection(nn.Module) :
  def __init__(self , layers_size ,shortcut_con):

    super().__init__()
    self.shortcut_con = shortcut_con
    self.layers = nn.ModuleList([nn.Sequential(nn.Linear(layers_size[0],layers_size[1]) , gelu() ),
                                nn.Sequential(nn.Linear(layers_size[1],layers_size[2]) , gelu() ),
                                nn.Sequential(nn.Linear(layers_size[2],layers_size[3]) , gelu() ),
                                nn.Sequential(nn.Linear(layers_size[3],layers_size[4]) , gelu() ),
                                nn.Sequential(nn.Linear(layers_size[4],layers_size[5]) , gelu() )]
                                )
  def forward(self ,x ) :
    for layer in self.layers :
      layer_op = layer(x)
      if self.shortcut_con and x.shape== layer_op.shape :
        x=x+layer_op
      else :
        x= layer_op
    return x  
  
layer_size = [3,3,3,3,3,1]
torch.manual_seed(123)
inputs = torch.randn(5,3)
target = torch.randn(5,1)
loss = nn.MSELoss()

model = shortcut_connection(layer_size,True)
op = model(inputs)
loss = loss(op ,target)
loss.backward()