import math
import torch
import torch.nn as nn

class PositionalEmbedding(nn.Module):
    def __init__(self, vocab_size, embedding_dim, max_seq_len, dropout=0.1):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )
        self.position_embedding = nn.Embedding(
            num_embeddings=max_seq_len,
            embedding_dim=embedding_dim
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch_size, seq_len = x.size()
        positions = torch.arange(0, seq_len, dtype=torch.long, device=x.device)
        token_embedding = self.token_embedding(x) * math.sqrt(self.embedding_dim)
        position_embedding = self.position_embedding(positions)
        return self.dropout(token_embedding + position_embedding)

vocab = {"<PAD>": 0, "<UNK>": 1, "আমি": 2, "ভাত": 3, "জল": 4, "খাই": 5}
max_seq_len = 10
embedding_dim = 6
sentences = torch.tensor([[2, 4, 5, 2]], dtype=torch.long)  # "আমি জল খাই আমি"

embedding_layer = PositionalEmbedding(vocab_size=len(vocab), embedding_dim=embedding_dim, max_seq_len=max_seq_len)
output = embedding_layer(sentences)

print("1st ami embedding:", output[0][0])
print("2nd ami embedding:", output[0][3])

# nn.Linear => model ar mogoj #
# atar kaj holo: embedding_dim (6) theke vocab_size (6) ar protiti word-er jonno score (logits) ber kora #
# এটি প্রতিটি শব্দের ৬টি ফিচার (embedding_dim=6) ইনপুট হিসেবে নিয়ে, ভোকাবুলারির মোট ৬টি শব্দের (vocab_size=6) প্রতিটির জন্য একটি করে র' স্কোর বা Logits বের করে।
#6 ta input ar 6 ta output (vocab_size)#
brain_layer = nn.Linear(in_features=embedding_dim, out_features=len(vocab)) 
# brain_layer = nn.Linear(in_features=embedding_layer.embedding_dim, out_features=len(vocab)) # same kaj kore #

# এখানে ৪টি শব্দের প্রতিটির পরের শব্দ কী হতে পারে, তার প্রেডিকশন স্কোর তৈরি হয়েছে!
output_scores = brain_layer(output)

print("\n porer word gussing score shape:\n", output_scores.shape)
print("all scores:\n", output_scores)

# output => all scores: 
# tensor([[ 
#     [ 0.5080,  3.6235,  3.8553,  1.0479, -0.3699, -1.8407], ইনপুটের ১ম শব্দ "আমি" দেখার পরের প্রেডিকশন। এখানে সবচেয়ে বড় সংখ্যা 3.8553 (index 2, অর্থাৎ "আমি")
#     [-3.0015,  1.0844, -1.7137, -6.9307,  2.4881,  1.5875], ইনপুটের ২য় শব্দ "জল" দেখার পরের প্রেডিকশন। এখানে সবচেয়ে বড় সংখ্যা 2.4881 (index 4, অর্থাৎ "জল")।
#     [ 2.6298, -4.4253, -2.1706,  0.5891, -0.7840, -1.1811], ইনপুটের ৩য় শব্দ "খাই" দেখার পরের প্রেডিকশন। এখানে সবচেয়ে বড় সংখ্যা 2.6298 (index 0, অর্থাৎ "<PAD>")।
#     আর ভোকাবুলারি অনুযায়ী index 0 মানে <PAD>। অর্থাৎ, মডেলটি অনুমান করছে "খাই" শব্দের পরের শব্দটি হবে <PAD>।
#     [-0.9589,  4.0948,  2.2354,  0.4490,  0.2158, -0.6379]]] ইনপুটের শেষ শব্দ "আমি"-এর পরের নতুন শব্দ কী হবে তার প্রেডিকশন। এখানে সবচেয়ে বড় সংখ্যা 4.0948 (index 1, অর্থাৎ "<UNK>")
# )

# torch.arange(0, seq_len/len(sentences)) =>python ar range() ar motoe just list ar bodole Tensor return kore tensor([0,1,2,3])#
# sentance a 4te word thakle tader chair no hobe 0, 1, 2, 3 | ai no gulo position_embedding a pathale protita position ar jonno vector create hobe #

# tensor([[[-1.6204, -1.8831,  1.5293,  0.2814, -0.0152,  1.0724],
#          [-2.4764, -1.5465,  1.2226,  0.5850,  0.7956, -1.0968],
#          [-0.3802, -0.5036, -0.2987, -0.4582, -1.0726,  0.7785],
#          [-1.4011, -1.5860,  1.9902,  0.9443,  1.0719,  0.1011]]]
# )
# 1.5293 => ami (1st) .5293 ar 1.9902 => ami (2nd ami) but .9902 but dashomik ar value gulo alada. #

# max_seq_len = 10 => mane model ak nishase sob cheye kota words porte parbe (context window) #

# nn.Linear(in_features=embedding_dim, out_features=len(vocab))=> y = x*W + b => input ar sathe kichu weight multiply kore bias jog kora #