import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# অটোমেটিক GPU বা CPU সেটআপ
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device, "\n")

# পজিশনাল এম্বেডিং লেয়ার 
class PositionalEmbedding(nn.Module):
    def __init__(self, vocab_size, embedding_dim, max_seq_len, dropout=0.1):
        super().__init__()
        self.embedding_dim = embedding_dim
        # টোকেন এম্বেডিং লেয়ার
        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )
        # পজিশন এম্বেডিং লেয়ার
        self.position_embedding = nn.Embedding(
            num_embeddings=max_seq_len,
            embedding_dim=embedding_dim
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch_size, seq_len = x.size()
        positions = torch.arange(0, seq_len, dtype=torch.long, device=x.device) # ইনপুটে ২টি শব্দ থাকলে [] (পজিশন ইনডেক্স) তৈরি করে। (tai, "আমি" 2 নম্বরে এবং "ভাত" 3 নম্বরে আছে)।

        # টোকেন এম্বেডিং স্কেলিং + পজিশন এম্বেডিং
        token_embedding = self.token_embedding(x) * math.sqrt(self.embedding_dim) 
        position_embedding = self.position_embedding(positions)

        return self.dropout(token_embedding + position_embedding)
    
# Self-Attention লেয়ার (মডেলের আসল মস্তিষ্ক)
class SelfAttention(nn.Module):
    def __init__(self, embedding_dim, max_seq_len, dropout=0.1):
        super().__init__()
        self.embedding_dim = embedding_dim

        # self-attention layer #
        # Query, Key, Value তৈরি করার ৩টি Linear লেয়ার
        self.query = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.key = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.value = nn.Linear(embedding_dim, embedding_dim, bias=False)

        self.out_proj = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

        # ভবিষ্যতের শব্দ লুকানোর Causal Mask (Buffer হিসেবে সেভ থাকবে) #
        mask = torch.triu(torch.ones(max_seq_len, max_seq_len) * float('-inf'), diagonal=1).bool()
        self.register_buffer("mask", mask)

    def forward(self, x):
        B, T, C = x.shape # Batch, Seq_len, Embedding_dim

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Q এবং K-এর মধ্যে মিল (Attention Score) হিসাব ও স্কেলিং #
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(C)

        # ভবিষ্যতের শব্দগুলোর স্কোর -inf করে দেওয়া (যাতে Softmax করলে 0 হয়ে যায়)
        scores = scores.masked_fill(self.mask[:T, :T], float('-inf'))

        # কোন শব্দের ওপর কত % মনোযোগ দেবে
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # মনোযোগ অনুযায়ী Value থেকে তথ্য সংগ্রহ
        out = attn_weights @ V
        return self.out_proj(out)

# আপগ্রেডেড ModelSLM (Embedding -> Self-Attention -> Brain Layer) #
class ModelSLM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, max_seq_len, dropout=0.1):
        super().__init__() # pytorch ke janalam je atai asol nural network #
        self.embedding = PositionalEmbedding(vocab_size, embedding_dim, max_seq_len, dropout)

        # Self-Attention এবং LayerNorm যুক্ত করা হলো
        self.norm = nn.LayerNorm(embedding_dim)
        self.attention = SelfAttention(embedding_dim, max_seq_len, dropout)

        self.brain_layer = nn.Linear(in_features=embedding_dim, out_features=vocab_size, bias=False)
        self.brain_layer.weight = self.embedding.token_embedding.weight

    def forward(self, x, targets=None):
        x = self.embedding(x) # Shape: (batch_size, seq_len, embedding_dim)
        x = x + self.attention(self.norm(x))

        logits = self.brain_layer(x) # Shape: (batch_size, seq_len, vocab_size)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            # loss_fn = nn.CrossEntropyLoss(ignore_index=0)
            # loss = loss_fn(logits.view(B * T, C), targets.view(B * T))

            #বারবার অবজেক্ট না বানিয়ে সরাসরি F.cross_entropy ব্যবহার
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T), ignore_index=0)

        return logits, loss

vocab = {"<PAD>": 0, "<UNK>": 1, "আমি": 2, "ভাত": 3, "জল": 4, "খাই": 5, "তুমি": 6, "খাও": 7}
id_to_word = {v: k for k, v in vocab.items()}
vocab_size = len(vocab)
embedding_dim = 6
max_seq_len = 10

# মডেল তৈরি
model = ModelSLM(vocab_size, embedding_dim, max_seq_len).to(device)  # to(device)=> GPU বা CPU তে স্থানান্তর
# অপটিমাইজার তৈরি (Learning Rate = 0.05)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.02) # lr=10.0 দিলে মডেলের ওয়েটগুলো এত বড় লাফ দেবে যে লস কমার বদলে বেড়ে Loss: NaN (Not a Number) হয়ে পুরো ট্রেনিং ক্র্যাশ করবে (একে Exploding Gradients বলে)।

inputs = torch.tensor([
    [ 2, 3 ],  # "আমি ভাত"
    [ 6, 4 ]   # "তুমি জল"
], dtype=torch.long, device=device)
targets = torch.tensor([
    [ 3, 5 ],  # "ভাত খাই"
    [ 4, 7 ]   # "জল খাও"
], dtype=torch.long, device=device)

# ১০০ ধাপের ট্রেনিং লুপ
model.train()
for step in range(100):
    optimizer.zero_grad()  # গ্রেডিয়েন্ট রিসেট | আগের গ্রেডিয়েন্ট মুছে ফেলা
    logits, loss = model(inputs, targets)  # ফরওয়ার্ড পাস ও লস হিসাব
    loss.backward()  # ব্যাকওয়ার্ড পাস | ব্যাকপ্রোপাগেশন | (ভুল সংশোধনের হিসাব)
    optimizer.step()  # ওয়েট আপডেট

    if step % 20 == 0:
        print(f"Step {step}, Loss: {loss.item():.4f}")

model.eval()
with torch.no_grad():
    test_1 = torch.tensor([[2, 3]], dtype=torch.long, device=device) # "আমি ভাত" -> উত্তর হওয়া উচিত "খাই"
    test_2 = torch.tensor([[6, 4]], dtype=torch.long, device=device) # "তুমি জল" -> উত্তর হওয়া উচিত "খাও"
    
    pred_1 = torch.argmax(model(test_1)[0][0, -1]).item()
    pred_2 = torch.argmax(model(test_2)[0][0, -1]).item()

print("\n'ami vat'-এর পর:", id_to_word[pred_1])
print("'tumi jol'-এর পর:", id_to_word[pred_2])