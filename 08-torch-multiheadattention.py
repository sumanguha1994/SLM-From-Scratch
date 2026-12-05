import torch
import torch.nn as nn

seq_len = 4
embedding_dim = 8
num_heads = 2 # koti alada chokhe setance take dekhbe #

# akti kalponik sentance ar data create korlam #
x = torch.randn(1, seq_len, embedding_dim) # batch_size=1, seq_len=4, embedding_dim=8

# self-attention layer #
# nn.MultiheadAttention হলো PyTorch-এর তৈরি করা রেডিমেড ব্লক #
# nn.MultiheadAttention => Query, Key, Value, Dot Product, Masking #
attention = nn.MultiheadAttention(
    embed_dim=embedding_dim, 
    num_heads=num_heads, 
    batch_first=True
)

# 2no word jeno 3 ba 4no words ke age na dekhe ney #
# Causal Mask (True মানে ভবিষ্যতের শব্দ দেখা নিষেধ) #
mask = torch.triu(torch.ones(seq_len, seq_len) * float('-inf'), diagonal=1).bool() # upper triangular matrix create korlam, diagonal=1 mane main diagonal er upor sob 1 hobe, main diagonal ar niche 0 hobe
# attention chalam (Query, key, value-> ai 3te amader x) #
output, attention_weights = attention(x, x, x, attn_mask=mask)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("kono word ager kon word ar dike attention diche \n:")
print(torch.round(attention_weights[0], decimals=2)) # attention weights ke 2 decimal e round kore print korlam

# Self-Attention কীভাবে কাজ করে?
# প্রতিটি শব্দ (x) থেকে ৩টি আলাদা ভেক্টর তৈরি হয়:
# 1. Query (Q): শব্দটি কী খুঁজছে? (যেমন: "খাই" শব্দটি খুঁজছে "কে খায়?" বা "কী খায়?")
# 2. Key (K): প্রতিটি শব্দের নিজের পরিচয় কী? (যেমন: "ভাত" বলছে "আমি একটি খাবার")
# 3. Value (V): শব্দের ভেতরের আসল তথ্য

# এরপর (Q x K^T) গুণ করে দেখা হয় কোন শব্দের সাথে কোন শব্দের মিল বেশি
# ভবিষ্যতের শব্দগুলো মাস্ক (-inf) দিয়ে ঢেকে দেওয়া হয়, এবং Softmax করে V-এর সাথে গুণ করা হয়।