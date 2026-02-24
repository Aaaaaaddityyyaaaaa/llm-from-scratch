from gelu import gelu
from multihead_unified import multi_head_unified_v1 as attn
from layer_norm import layer_norm_v1 as lnorm
from feed_forward import feed_foward as ff


GPT_config_124M = {
  "vocab_size":50257,
  "context_length" : 1024 , 
  "emb_dim" : 768, 
  "n_heads" : 12,
  "n_layers":12,
  "drop_rate":0.1,
  "qkv_bias" :False
}

import torch 
import torch.nn as nn


class Dummy_Gpt_2_model(nn.Module) :
  def __init__(self, cfg):
    super().__init__()
    self.token_emb = nn.Embedding(cfg["vocab_size"],cfg["emb_dim"])
    self.pos_emb = nn.Embedding(cfg["context_length"] , cfg["emb_dim"])
    self.drop_emb = nn.Dropout(cfg["drop_rate"])

    self.trf_block = nn.Sequential(*[DummyTransformer(cfg) for _ in range(cfg["n_layers"])])
    self.final_norm = lnorm(cfg)
    self.out_head = nn.Linear(cfg["emb_dim"] , cfg["vocab_size"])
  
  def forward(self , in_idx):
    batch_size  , seq_len = in_idx.shape
    token_embs = self.token_emb(in_idx)
    pos_embs = self.pos_emb(torch.arange(seq_len , device=in_idx.device))
    x = token_embs+pos_embs
    x = self.drop_emb(x)
    x = self.trf_block(x)
    x = self.final_norm(x)
    logits = self.out_head(x)
    return logits



  

class DummyTransformer(nn.Module) :
  def __init__(self ,cfg ):
    super().__init__()
    self.layers = nn.ModuleList([lnorm(cfg) ,attn(cfg["emb_dim"] , cfg["emb_dim"] , cfg["n_heads"]) ,nn.Dropout(cfg["drop_rate"]) , lnorm(cfg), ff(cfg) , nn.Dropout(cfg["drop_rate"])  
                                 ])
     
  
  def forward(self , x ) :
    count =  0 
    xin = x
    layer_op = x
    for layer in  self.layers :
      count= count+1
      layer_op  = layer(layer_op)  
      if(count%3==0) :
        xnew = xin
        xin = layer_op
        layer_op = xnew+ layer_op
         
    return layer_op
              
       