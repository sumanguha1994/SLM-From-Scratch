import torch
import torch.nn as nn

vocab = {"<PAD>": 0, "<UNK>": 1, "আমি": 2, "ভাত": 3, "জল": 4, "খাই": 5}
vocab_size = len(vocab) # মোট ৬টি টোকেন
embedding_dim = 6 # প্রতিটি টোকেনের জন্য 6টি সংখ্যা/বৈশিষ্ট্য/ফিচার ব্যবহার হবে
max_seq_len = 10 # সর্বোচ্চ বাক্যের দৈর্ঘ্য 10 => model ak sathe 10 ta word ar lomba sentence mone rakhte parbe

# word ar artho/meaning chenar table #
token_embedding = nn.Embedding(
    num_embeddings=vocab_size, # মোট টোকেন সংখ্যা
    embedding_dim=embedding_dim, # প্রতিটি টোকেনের জন্য বৈশিষ্ট্য সংখ্যা
    padding_idx=0 # PAD টোকেনের ভেক্টর সবসময় 0
)

# word position chenar table #
position_embedding = nn.Embedding(
    num_embeddings=max_seq_len, # সর্বোচ্চ বাক্যের দৈর্ঘ্য
    embedding_dim=embedding_dim # প্রতিটি টোকেনের জন্য বৈশিষ্ট্য সংখ্যা
)

# amader sentence: "ami vat khai ami" => [2,3,5,2]#
# len(sentences) এর বদলে sentences.shape[1] ব্যবহার করতে হবে (যা 4 দেবে)
sentences = torch.tensor([
    [2, 4, 5, 2]
], dtype=torch.long)
# protita words ar position number #
positions = torch.arange(0, sentences.shape[1], dtype=torch.long)

# token_embedding(sentences): প্রতিটি শব্দের মূল অর্থ (Semantic Meaning) বের করে। এখানে প্রথম "আমি" (index 0) এবং শেষের "আমি" (index 3)—দুটোরই ভেক্টর হুবহু এক।#
# position_embedding(positions): প্রতিটি শব্দ বাক্যের কত নম্বর স্থানে বসেছে (0, 1, 2, 3) তার জন্য আলাদা ভেক্টর তৈরি করে। #
x = token_embedding(sentences) + position_embedding(positions)

# x হলো 3D টেনসর, তাই প্রথম বাক্যের শব্দগুলো দেখতে x[0][index] দিতে হবে
print("postition add korar por 1st ami:\n", x[0][0])
print("postition add korar por 2nd ami:\n", x[0][3])
