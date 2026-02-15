import torch

def create_embedding(vocabulary , dimension) :
  embedding_model = torch.nn.Embedding(len(vocabulary) , dimension )