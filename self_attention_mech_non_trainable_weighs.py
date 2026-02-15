import torch
import matplotlib as plt 
from mpl_toolkits.mplot3d import Axes3D

#your journey starts here with one step
inputs= torch.tensor(
  [[0.43,0.15,0.89],
   [0.55,0.87,0.66],
   [0.57,0.85,0.64],
   [0.22,0.58,0.33],
   [0.77,0.25,0.10],
   [0.05,0.80,0.55]]
  )
query = inputs[1]
attention_score_2 = torch.empty(inputs.shape[0])
for i ,x_i in enumerate (inputs) :
  attention_score_2[i] = torch.dot(x_i , query)
print("attention_score : " , attention_score_2)
attention_weight_2 = torch.softmax(attention_score_2,dim=0)
print("attention_weight : ",attention_weight_2)

context_vector_2 = torch.empty(inputs.shape[1])
context_vector = torch.empty_like(inputs)
for i ,x_i in enumerate (inputs) :
  context_vector[i] = torch.multiply(inputs[i] , attention_weight_2[i])
context_vector_2 = context_vector.sum(dim=0)
print("context vector for journey : " , context_vector_2)
attention_scores = inputs@inputs.T
attention_weights = torch.softmax(attention_scores ,dim=-1)
all_context_vectors = attention_weights@inputs
print("all context vectors : " , all_context_vectors )
