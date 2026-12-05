import torch
from torch.nn.utils.rnn import pad_sequence 
import torch.nn as nn #nural network ar sob readymade block akhane thake#

# #amader kache 4 ta bengali words ache (আমি = 0, ভাত = 1, খাই = 2, জল = 3)#
# vocab_size = 4 #token size
# embedding_dim = 3 #embedding vector size# #protiti token ba word er jonno bisistho dasomik sonkha/বৈশিষ্ট্য/ফিচার use korbo#
# #প্রজেক্টে শব্দের গভীর অর্থ বোঝার জন্য embedding_dim সাধারণত 64, 128, বা 256 রাখা হয়#

# #embedding layer create korlam#
# embadding_layer = nn.Embedding(
#     num_embeddings=vocab_size, #mota kota words ache#
#     embedding_dim=embedding_dim #protiti token ba word er jonno kota kore sonkha thakbe#
# )

# # আমি ভাত খাই => [0,1,2]#
# sentances = torch.tensor(
#     [0,1,2],
#     dtype=torch.long
# )

# # আমি ভাত খাই-> words gulo ke embedding_layer diye pass korbo #
# embedded_sentences = embadding_layer(sentances) #word_vectors#

# print("embedded_sentences ba output shape: ", embedded_sentences.shape) #3 ta words, protiti word er jonno 3 ta sonkha thakbe#
# print("protita words ar vectors ", embedded_sentences)

#--- alternative best-way ---#
vocab = {"<PAD>": 0, "<UNK>": 1, "আমি": 2, "ভাত": 3, "জল": 4, "খাই": 5}
vocab_size = len(vocab) # মোট ৬টি টোকেন
embedding_dim = 5

# Embedding Layer (padding_idx=0 দিলে PAD টোকেনের ভেক্টর সবসময় 0 থাকবে) #
embedding_layer = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=embedding_dim,
    padding_idx=0
)

# সঠিক টোকেন দিয়ে বাক্য: "আমি ভাত খাই" -> [2, 3, 5] এবং "আমি জল খাই" -> [2, 4, 5] #
sentences = torch.tensor([
    [2, 4, 5]
], dtype=torch.long)
embedded_sentences = embedding_layer(sentences)

# -- testing -- #
# sentances = [
#     torch.tensor([0,1,2], dtype=torch.long),
#     torch.tensor([0,3,2], dtype=torch.long),
#     torch.tensor([0,4,5,1,2], dtype=torch.long)
# ]
# padded_data = pad_sequence(sentances, batch_first=True, padding_value=0)
# embedded_sentences = embedding_layer(padded_data)

print("embedded_sentences ba output shape: ", embedded_sentences.shape) #3 ta words, protiti word er jonno 4 ta sonkha thakbe#
print("protita words ar vectors ", embedded_sentences)