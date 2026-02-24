import torch 
import torch.nn as nn

class multi_head_unified_v1(nn.Module) :
  def __init__(self,d_in ,d_out ,heads):
    super().__init__()
    self.d_out = d_out
    self.num_heads = heads
    self.head_dim = d_out//heads
    
    self.w_query = nn.Linear(d_in ,d_out)
    self.w_key = nn.Linear(d_in ,d_out)
    self.w_value = nn.Linear(d_in , d_out)

    self.dropout = nn.Dropout(p=0.5 , inplace = False)

  def forward(self ,x):
    queries = self.w_query(x)
    keys = self.w_key(x)
    values = self.w_value(x)
    queries  = queries.reshape(x.shape[0],x.shape[1], self.num_heads , self.head_dim)
    keys  = keys.reshape(x.shape[0],x.shape[1], self.num_heads , self.head_dim)
    values  = values.reshape(x.shape[0],x.shape[1], self.num_heads , self.head_dim)

    queries = queries.transpose(1,2)
    keys = keys.transpose(1,2)
    values = values.transpose(1,2)

    attn_score = queries@keys.transpose(2,3)

    mask = torch.triu(torch.ones(attn_score.shape[2] , attn_score.shape[3]) , diagonal=1).bool()
    masked_score = torch.masked_fill(attn_score , mask=mask , value= -torch.inf)
    attn_weight = torch.softmax(masked_score/self.head_dim**0.5 , dim=-1)
    attn_weight = self.dropout(attn_weight)
    
    context_vector = attn_weight@values
    context_vector = context_vector.transpose(1,2)
    context_vector  = context_vector.reshape(x.shape[0], x.shape[1] ,self.d_out)
    return context_vector
    



