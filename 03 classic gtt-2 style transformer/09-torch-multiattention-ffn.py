import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# অটোমেটিক GPU বা CPU সেটআপ
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device, "\n")

# পজিশনাল এম্বেডিং লেয়ার 
class PositionalEmbedding(nn.Module):
    def __init__(self, vocab_size, embedding_dim, max_scq_len, dropout = 0.1):
        super().__init__()
        self.embedding_dim = embedding_dim;
        # টোকেন এম্বেডিং লেয়ার
        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )
        # পজিশন এম্বেডিং লেয়ার
        self.position_embedding = nn.Embedding(
            num_embeddings=max_scq_len,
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

# Self-Attention লেয়ার (মডেলের আসল মস্তিষ্ক) | Single-Head Attention (অর্থাৎ এখানে num_heads = 1)
class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads, max_seq_len, dropout=0.1):
        super().__init__()
        # embedding_dim অবশ্যই num_heads দিয়ে সমানভাবে ভাগ হতে হবে
        assert embedding_dim % num_heads == 0, "embedding_dim must be divisible by num_heads"
        
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads # প্রতিটি হেডের সাইজ

        # Attention ar jonno Query, Key, Value তৈরি করার ৩টি Linear লেয়ার
        self.query = nn.Linear(embedding_dim, embedding_dim, bias=False) # nn.Linear(in_features, out_features) here in_features = embedding_dim | out_features = embedding_dim
        self.key = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.value = nn.Linear(embedding_dim, embedding_dim, bias=False)

        self.out_proj = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

        # ভবিষ্যতের শব্দ লুকানোর Causal Mask
        mask = torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("mask", mask)

    def forward(self, x):
        B, T, C = x.shape # Batch, Seq_len, Embedding_dim

        # ১. Q, K, V বের করে num_heads ভাগে ভাগ করা: (B, T, C) -> (B, num_heads, T, head_dim)
        Q = self.query(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # ২. প্রতিটি হেডের জন্য আলাদাভাবে Attention Score হিসাব (head_dim দিয়ে ভাগ)
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_dim) # Shape: (B, num_heads, T, T)

        # ৩. ভবিষ্যতের শব্দগুলোর স্কোর -inf করে দেওয়া
        scores = scores.masked_fill(self.mask[:T, :T], float('-inf'))

        # ৪. Softmax ও Dropout
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # ৫. মনোযোগ অনুযায়ী Value থেকে তথ্য সংগ্রহ: (B, num_heads, T, head_dim)
        out = attn_weights @ V

        # ৬. সব হেডের তথ্য আবার একসাথে জোড়া লাগানো: (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)
    
# Feed-Forward Network (মডেলের চিন্তা করার অংশ)
class FeedForward(nn.Module):
    def __init__(self, embedding_dim, dropout=0.1):
        super().__init__()
        # ভেতরের লেয়ারটি ৪ গুণ বড় করা হয় (Standard Transformer Rule)
        # nn.Sequential: PHP/JS-এ যেমন Middleware বা Pipeline থাকে, nn.Sequential ঠিক তেমনই—একটির পর একটি লেয়ার সাজিয়ে রাখলে ডেটা অটোমেটিক সবার ভেতর দিয়ে চলে যায়।
        self.net = nn.Sequential(
            # nn.Linear(in_features, out_features) #
            nn.Linear(embedding_dim, 4 * embedding_dim, bias=False), # প্রসারণ (Expand)
            nn.GELU(), # নন-লিনিয়ার অ্যাক্টিভেশন
            nn.Linear(4 * embedding_dim, embedding_dim, bias=False), # সংকোচন (Compress)
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

# সম্পূর্ণ Transformer Block (Attention + FeedForward একসাথে)
class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, max_seq_len, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.attn = MultiHeadAttention(embedding_dim, num_heads, max_seq_len, dropout)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.ffn = FeedForward(embedding_dim, dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x)) # ১ম ধাপ: তথ্য সংগ্রহ
        x = x + self.ffn(self.norm2(x))  # ২য় ধাপ: তথ্য প্রসেস
        return x
    
# ModelSLM (Embedding -> Transformer Block (Self-Attention + FeedForward) -> Brain Layer)
class ModelSLM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, num_heads, n_layers, max_seq_len, dropout=0.1):
        super().__init__()
        self.embedding = PositionalEmbedding(vocab_size, embedding_dim, max_seq_len, dropout)

        # n_layers সংখ্যক TransformerBlock পরপর বসানো হলো
        # nn.ModuleList: সাধারণ Python লিস্ট ([])-এর বদলে nn.ModuleList ব্যবহার করতে হয়, যাতে PyTorch বুঝতে পারে যে 
        # এই লিস্টের ভেতরে থাকা সবগুলো লেয়ারই মডেলের অংশ এবং model.parameters() বা .to(device) চালালে সবগুলো একসাথে কাজ করে।
        self.blocks = nn.ModuleList([
            TransformerBlock(embedding_dim, num_heads, max_seq_len, dropout)
            for _ in range(n_layers)
        ])

        self.final_norm = nn.LayerNorm(embedding_dim)

        self.brain_layer = nn.Linear(in_features=embedding_dim, out_features=vocab_size, bias=False)
        self.brain_layer.weight = self.embedding.token_embedding.weight

    def forward(self, x, targets=None):
        x = self.embedding(x)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        logits = self.brain_layer(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T), ignore_index=0)

        return logits, loss

# --- টেস্ট করা যাক ---
vocab = {"<PAD>": 0, "<UNK>": 1, "আমি": 2, "ভাত": 3, "জল": 4, "খাই": 5, "তুমি": 6, "খাও": 7}
id_to_word = {v: k for k, v in vocab.items()}
vocab_size = len(vocab)
embedding_dim = 8
max_seq_len = 10
num_heads = 2
n_layers = 2

# embedding_dim=8 দিয়েছি যাতে num_heads=2 দিয়ে সমানভাবে ভাগ করা যায় (8 / 2 = 4)
model = ModelSLM(
    vocab_size=len(vocab), 
    embedding_dim=embedding_dim, 
    num_heads=num_heads, 
    n_layers=n_layers,
    max_seq_len=max_seq_len
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)

inputs = torch.tensor([[2, 3], [6, 4]], dtype=torch.long, device=device)  # "আমি ভাত", "তুমি জল"
targets = torch.tensor([[3, 5], [4, 7]], dtype=torch.long, device=device) # "ভাত খাই", "জল খাও"

model.train()
for step in range(150):
    optimizer.zero_grad()
    logits, loss = model(inputs, targets)
    loss.backward()
    optimizer.step()

    if step % 20 == 0:
            print(f"Step {step}, Loss: {loss.item():.4f}")

    # লস 0.002-এর নিচে নামলেই ট্রেনিং বন্ধ (Early Stopping)
    if loss.item() < 0.002:
        print(f"Target loss reached at Step {step}! Stopping early.")
        break

model.eval()
with torch.no_grad():
    test_1 = torch.tensor([[2, 3]], dtype=torch.long, device=device)
    test_2 = torch.tensor([[6, 4]], dtype=torch.long, device=device)
    print("'আমি ভাত'-এর পর:", id_to_word[torch.argmax(model(test_1)[0][0, -1]).item()])
    print("'তুমি জল'-এর পর:", id_to_word[torch.argmax(model(test_2)[0][0, -1]).item()])
