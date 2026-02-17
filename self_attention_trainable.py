import torch
inputs= torch.tensor(
  [[0.43,0.15,0.89],
   [0.55,0.87,0.66],
   [0.57,0.85,0.64],
   [0.22,0.58,0.33],
   [0.77,0.25,0.10],
   [0.05,0.80,0.55]]
  )

x_2 = inputs[1]
d_in = inputs.shape[1]
d_out = 2

torch.manual_seed(123)
w_query = torch.nn.Parameter(torch.rand(d_in ,d_out) , requires_grad=False)
w_key = torch.nn.Parameter(torch.rand(d_in ,d_out) , requires_grad=False)
w_value = torch.nn.Parameter(torch.rand(d_in ,d_out) , requires_grad=False)

#print(w_query)

#query_2 = x_2@w_query
#key_2 = x_2@w_key
#value_2 = x_2@w_value

#print("query matrix 2 : ",query_2)

query = inputs@w_query
value = inputs@w_value
key = inputs@w_key

print("query matrix :" , query)
print("value matrix :",value)
print("key matrix :", key)

#we further deal with key value and query matrix
#now we compute attention score between query and key matrix
attn_score = query@key.T
print("attention_score :" , attn_score)



# attn_score scale by sqrt d_keys and then softmax
attn_weight = torch.softmax(attn_score / 2**0.5, dim=-1)
print("attention_weight : ",attn_weight)

context_vector = attn_weight@value
print("context_vector : ", context_vector)