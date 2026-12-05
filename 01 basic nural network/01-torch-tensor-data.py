import torch
#pad_sequence ব্যবহার করে আপনি খুব সহজেই অটোমেটিক প্যাডিং করতে পারেন
from torch.nn.utils.rnn import pad_sequence 

# #2to bengali words ke sajalam#
# # আমি ভাত খাই # -> [0,1,2]
# # আমি জল খাই # -> [0,3,2]
# data = torch.tensor(
#     [[0,1,2], [0,3,2]],
#     dtype=torch.long
# )

# print("tensor data:\n ", data)
# print("tensor data shape: ", data.shape)

# #--- add one more ---#
# # আমি ডাল দিয়ে ভাত খাই # -> [0,4,5,1,2]   #token size is 4. so maker previous tokens length as 4 (pad with "0"=> [0,1,2] == [0,1,2,0])#
# new_data = torch.tensor(
#     [[0,1,2,0,0], [0,3,2,0,0], [0,4,5,1,2]], 
#     dtype=torch.long
# )
# print("new tensor data:\n ", new_data)
# print("new tensor data shape: ", new_data.shape)

#--- alternative best-way ---#
sentances = [
    torch.tensor([0,1,2], dtype=torch.long),
    torch.tensor([0,3,2], dtype=torch.long),
    torch.tensor([0,4,5,1,2], dtype=torch.long)
]
padded_data = pad_sequence(sentances, batch_first=True, padding_value=0)
print("padded tensor data:\n ", padded_data)
print("padded tensor data shape: ", padded_data.shape)