import math
import torch
import torch.nn as nn

# nn.Module: PyTorch-এর সব লেয়ার এই ক্লাস থেকে তৈরি হয়। এটি ব্যবহার করলে মডেল ট্রেনিং (backward()), সেভ করা এবং GPU-তে নেওয়া অটোমেটিক হয়ে যায়।
class LearnedPositionalEmbedding(nn.Module):
    def __init__(self, vocab_size, embedding_dim, max_seq_len, dropout=0.1):
        super().__init__()
        self.embedding_dim = embedding_dim
        # এটি একটি (6 / 6) টেবিল। ভোকাবুলারির ৬টি শব্দের প্রতিটির জন্য ৬টি করে দশমিক সংখ্যা এখানে জমা থাকে
        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )
        # এটি একটি (10 / 6) টেবিল। বাক্যের ০ থেকে ৯ নম্বর পজিশনের প্রতিটির জন্য ৬টি করে আলাদা সংখ্যা জমা থাকে, যা মডেলকে শব্দের অবস্থান চেনায়।
        self.position_embedding = nn.Embedding(
            num_embeddings=max_seq_len,
            embedding_dim=embedding_dim
        )
        # self.dropout(0.1): ট্রেনিংয়ের সময় এটি র‍্যান্ডমলি ১০% সংখ্যার মান 0 করে দেয়। এর ফলে মডেল ডেটা মুখস্থ না করে আসল প্যাটার্ন শিখতে বাধ্য হয়।
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch_size, seq_len = x.size()
        # যে ডিভাইসে (CPU বা GPU) ইনপুট আছে, সেখানেই position তৈরি হবে
        positions = torch.arange(0, seq_len, dtype=torch.long, device=x.device)

        # টোকেন এম্বেডিং স্কেলিং + পজিশন এম্বেডিং
        # math.sqrt(self.embedding_dim): টোকেন এম্বেডিংয়ের মানগুলোকে (approx 2.45) দিয়ে গুণ করে একটু বড় করা হয়, যাতে পজিশন এম্বেডিং যোগ করার পর শব্দের মূল অর্থ হারিয়ে না যায়।
        token_embedding = self.token_embedding(x) * math.sqrt(self.embedding_dim)
        position_embedding = self.position_embedding(positions)

        return self.dropout(token_embedding + position_embedding)

# --- টেস্ট করা যাক ---
vocab = {"<PAD>": 0, "<UNK>": 1, "আমি": 2, "ভাত": 3, "জল": 4, "খাই": 5}
sentences = torch.tensor([[2, 4, 5, 2]], dtype=torch.long)  # "আমি জল খাই আমি"

embedding_layer = LearnedPositionalEmbedding(vocab_size=len(vocab), embedding_dim=6, max_seq_len=10)
#যখন embedding_layer(sentences) কল করে, তখন ভেতরে এই ফাংশনটি চলে। এখানে x হলো ইনপুট বাক্য, যার আকার (1, 4)—অর্থাৎ batch_size = 1 এবং seq_len = 4।
output = embedding_layer(sentences)


print("Rotary positional embedding output shape:", output.shape)
print("1st ami embedding:", output[0][0])
print("2nd ami embedding:", output[0][3])

# output #
# Rotary positional embedding output shape: torch.Size([1, 4, 6]) -> ব্যাচে ১টি বাক্য আছে | বাক্যটিতে ৪টি শব্দ (আমি, জল, খাই, আমি) আছে | প্রতিটি শব্দ এখন ৬টি দশমিক সংখ্যার ভেক্টরে রূপান্তরিত হয়েছে।
# 1st ami embedding: tensor([-0.8654, -3.7261,  5.3675, -5.8514, -3.4972,  1.7466], grad_fn=<SelectBackward0>)
# 2nd ami embedding: tensor([ 0.7581, -2.5955,  3.2143, -5.8971, -0.3999, -0.0000], grad_fn=<SelectBackward0>)

# ১ম "আমি" এবং ২য় "আমি"-এর মান আলাদা
# কারণ প্রথমটির সাথে position 0 এবং দ্বিতীয়টির সাথে position 3-এর ভেক্টর যোগ হয়েছে

# ২য় "আমি"-এর শেষে -0.0000 কেন এলো?
# এটি nn.Dropout(0.1)-এর কাজ! ড্রপআউট লেয়ারটি র‍্যান্ডমলি এই সংখ্যাটিকে 0 করে দিয়েছে (আর বাকি সংখ্যাগুলোকে (1/(1 - 0.1) = 1.11) দিয়ে গুণ করে ব্যালেন্স করেছে)।

# torch.arange(0, seq_len/len(sentences)) =>python ar range() ar motoe just list ar bodole Tensor return kore tensor([0,1,2,3])#
# sentance a 4te word thakle tader chair no hobe 0, 1, 2, 3 | ai no gulo position_embedding a pathale protita position ar jonno vector create hobe #
