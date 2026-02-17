import torch.nn as nn
import torch
inputs= torch.tensor(
  [[0.43,0.15,0.89],
   [0.55,0.87,0.66],
   [0.57,0.85,0.64],
   [0.22,0.58,0.33],
   [0.77,0.25,0.10],
   [0.05,0.80,0.55]]
  )
class attention_v1(nn.Module) :
  def __init__(self , d_in ,d_out ) :
    self.w_query = nn.Parameter(torch.rand(d_in , d_out))
    self.w_key  = nn.Parameter(torch.rand(d_in ,d_out) )
    self.w_value = nn.Parameter(torch.rand(d_in,d_out))
  def forward(self ,x) :
    keys = x@self.w_key
    values = x@self.w_value
    queries= x@self.w_query

    attn_scores = queries @ keys.T
    attn_weights = torch.softmax(attn_scores/keys.shape[-1]**0.5 , dim=-1) 

    context_vector = attn_weights@values

    return context_vector

class attention_v2(nn.Module) :
  def __init__(self, d_in , d_out , qkv_bias = False):
    super().__init__()  

    self.w_query = nn.Linear(d_in,d_out,bias=qkv_bias)
    self.w_key = nn.Linear(d_in,d_out,bias=qkv_bias)
    self.w_value = nn.Linear(d_in,d_out,bias=qkv_bias)
  def forward(self , inputs) :
    keys = self.w_key(inputs)
    values = self.w_value(inputs)
    queries = self.w_query(inputs)
    attn_score = queries@keys.T
    attn_weight = torch.softmax(attn_score/keys.shape[-1],dim=-1)
    context_vectors = attn_weight@values
    return context_vectors    
  
sa_2 = attention_v2(3,2)
print(sa_2(inputs))