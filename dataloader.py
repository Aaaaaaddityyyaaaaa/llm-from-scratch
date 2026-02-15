from torch.utils.data import Dataset  , DataLoader
import torch
import tiktoken

class GPTDatasetV1(Dataset) :
  def __init__(self , txt , tokenizer ,  max_len , stride ) :
    self.inp_ids = []
    self.out_ids = []
    token_ids = tokenizer.encode(txt)
    for i in range(0,len(token_ids)-max_len , stride):
      input_tensor = token_ids[i:i+max_len]
      output_tensor = token_ids[i+1:i+max_len+1]
      self.inp_ids.append(torch.tensor(input_tensor))
      self.out_ids.append(torch.tensor(output_tensor))
  def __len__(self ) :
    return len(self.inp_ids)
  def __getitem__(self,idx):
    return self.inp_ids[idx],self.out_ids[idx]  
def data_loader(txt , batch_size=4 , max_length=256 , stride=128 , shuffle = True , drop_last=True,num_workers = 0 ) :
  tokenizer = tiktoken.get_encoding("gpt2")
  dataset = GPTDatasetV1(txt,tokenizer,max_length,stride)
  dataloader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=shuffle,
    drop_last=drop_last,
    num_workers=num_workers
  )
  return dataloader


if __name__ == "__main__" :
  with open("the-verdict.txt" , "r" , encoding="utf-8") as  f :
    raw = f.read()
  dataloader = data_loader(raw,batch_size=1,max_length=4,stride=1,shuffle=False)
  data_iter = iter(dataloader)
  first = next(data_iter)
  second = next(data_iter)
  print("first batch : ",first)
  print("second batch : ",second)