#causal attention masked attention the previous to query tokens are cosidered 
import torch
import torch.nn as nn
import math

class causalAttention_v1(nn.Module) :
  def __init__(self, d_in ,d_out , qkv_bias = False):
    super().__init__()
    self.w_key = nn.Linear(d_in,d_out,bias=False)
    self.w_query = nn.Linear(d_in,d_out,bias=False)
    self.w_value = nn.Linear(d_in,d_out,bias=False)
    self.dropout = torch.nn.Dropout(p=0.5,inplace=False)
  def forward(self , x) :
    b , seq , dim = x.shape 
    queries = self.w_query(x)
    keys = self.w_key(x)
    values = self.w_value(x)
    attention_score = queries@keys.transpose(1,2)
    context_length = x.shape[1]
    mask = torch.triu(torch.ones_like(attention_score) , diagonal=1 ).bool()
    masked_score =torch.masked_fill(attention_score, mask ,-torch.inf)
    attention_weight = torch.softmax(masked_score/x.shape[-1]**0.5 , dim=-1)
    dropped_weights = self.dropout(attention_weight)
    context_vector = dropped_weights@values
    return context_vector
  

