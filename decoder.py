from tokenizers import  Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
import torch
from torch.utils.data import DataLoader , Dataset
import pandas as pd

    
class Tokenize :
  def build(self , corpus) :
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(vocab_size=100 , special_tokens=["[PAD]", "[UNK]", "[SOS]", "[EOS]"])
    tokenizer.train_from_iterator(corpus , trainer)
    vocab  = tokenizer.get_vocab()
    return tokenizer


if __name__ =="__main__"  :
  print(torch.__version__)

  
  


  
