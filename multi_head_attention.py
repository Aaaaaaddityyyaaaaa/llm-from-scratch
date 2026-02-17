import torch 
import torch.nn as nn
class multi_head_v1(nn.Module) :
  def __init__(self , d_in , d_out , qkv_bias = False):
    super().__init__()
    self.w_key1 = nn.Linear(d_in ,d_out ,bias =qkv_bias)
    self.w_query1 = nn.Linear(d_in , d_out ,bias =qkv_bias)
    self.w_value1 = nn.Linear(d_in , d_out ,bias =qkv_bias)
    self.w_key2 = nn.Linear(d_in ,d_out ,bias =qkv_bias)
    self.w_query2 = nn.Linear(d_in , d_out ,bias =qkv_bias)
    self.w_value2 = nn.Linear(d_in , d_out ,bias =qkv_bias)
    self.dropout = nn.Dropout(p=0.5 , inplace=False)
  def forward(self , x ) :
    batch, seq , dim = x.shape  
    keys1 = self.w_key1(x)
    queries1 = self.w_query1(x)
    values1 = self.w_value1(x)
    keys2 = self.w_key2(x)
    queries2 = self.w_query2(x)
    values2 = self.w_value2(x)
    attention_score1 = queries1@keys1.transpose(1,2)
    attention_score2 = queries2@keys2.transpose(1,2)
    mask = torch.triu(torch.ones(seq,seq) , diagonal=1).bool()
    attn_masked1 =torch.masked_fill(attention_score1 , mask , -torch.inf)
    attn_masked2 = torch.masked_fill(attention_score2 , mask , -torch.inf)
    attn_weight1 = torch.softmax(attn_masked1/keys1.shape[-1]**0.5 , dim=-1 )
    attn_weight2 = torch.softmax(attn_masked2/keys2.shape[-1]**0.5 , dim=-1 )
    dropped_1 = self.dropout(attn_weight1)
    dropped_2 = self.dropout(attn_weight2)
    context_vector1 = dropped_1@values1
    context_vector2 = dropped_2@values2
    op_context = torch.concat([context_vector1,context_vector2],dim=-1)
    return op_context
  
x = torch.tensor(
    [
        [[0.1,0.2,0.3],
         [0.4,0.5,0.6],
         [0.7,0.8,0.9],
         [1.0,1.1,1.2]],

        [[1.2,1.1,1.0],
         [0.9,0.8,0.7],
         [0.6,0.5,0.4],
         [0.3,0.2,0.1]]
    ],
    dtype=torch.float32
)


multi = multi_head_v1(3,2)
print(multi(x))