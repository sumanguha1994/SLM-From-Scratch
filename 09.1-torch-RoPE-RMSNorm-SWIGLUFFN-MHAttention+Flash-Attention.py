import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# অটোমেটিক GPU বা CPU সেটআপ
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device, "\n")

# RoPE (Rotary Positional Embedding)
class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, head_dim, max_seq_len=2048, base=10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos())
        self.register_buffer("sin_cached", emb.sin())

    def _rotate_half(self, x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, q, k):
        # q, k shape: (B, num_heads, T, head_dim)
        T = q.shape[2]
        cos = self.cos_cached[:T, :].unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[:T, :].unsqueeze(0).unsqueeze(0)
        q_rot = (q * cos) + (self._rotate_half(q) * sin)
        k_rot = (k * cos) + (self._rotate_half(k) * sin)
        return q_rot, k_rot

# Multi-Head Attention + RoPE + Flash Attention
class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads, max_seq_len, dropout=0.1):
        super().__init__()
        assert embedding_dim % num_heads == 0, "embedding_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.dropout = dropout

        self.qkv_proj = nn.Linear(embedding_dim, 3 * embedding_dim, bias=False)
        self.out_proj = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.rope = RotaryPositionalEmbedding(self.head_dim, max_seq_len)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)

        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Q এবং K-এর ওপর RoPE প্রয়োগ করা হলো
        q, k = self.rope(q, k)

        # PyTorch-এর আল্টিমেট Flash Attention (is_causal=True অটোমেটিক মাস্কিং করে!)
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True
        )

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)

# SwiGLU Feed-Forward Network (GELU-এর আধুনিক বিকল্প)
class SwiGLUFeedForward(nn.Module):
    def __init__(self, embedding_dim, dropout=0.1):
        super().__init__()
        # SwiGLU-তে ৩টি ম্যাট্রিক্স থাকে বলে স্ট্যান্ডার্ড নিয়মে hidden_dim = (8/3) * embedding_dim করা হয়
        hidden_dim = int((8 / 3) * embedding_dim)
        # GPU অপ্টিমাইজেশনের জন্য 8-এর গুণিতক রাখা ভালো (নাহলে সাধারণ int রাখলেও চলবে)
        hidden_dim = max(8, (hidden_dim + 7) // 8 * 8)

        self.gate_proj = nn.Linear(embedding_dim, hidden_dim, bias=False) # কোন তথ্য ঢুকবে তার গেট
        self.up_proj = nn.Linear(embedding_dim, hidden_dim, bias=False)   # আসল তথ্য
        self.down_proj = nn.Linear(hidden_dim, embedding_dim, bias=False) # আবার ছোট করা
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # SwiGLU ফর্মুলা: Swish(Gate) * Up
        swish_gate = F.silu(self.gate_proj(x)) # F.silu মানেই Swish ফাংশন
        x = swish_gate * self.up_proj(x)
        return self.dropout(self.down_proj(x))

# আল্টিমেট Transformer Block (RMSNorm + RoPE Attention + SwiGLU)
class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, max_seq_len, dropout=0.1):
        super().__init__()
        self.norm1 = nn.RMSNorm(embedding_dim)
        self.attn = MultiHeadAttention(embedding_dim, num_heads, max_seq_len, dropout)
        self.norm2 = nn.RMSNorm(embedding_dim)
        self.ffn = SwiGLUFeedForward(embedding_dim, dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

# ModelSLM
class ModelSLM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, num_heads, n_layers, max_seq_len, dropout=0.1):
        super().__init__()
        # এখানে আর আলাদা position_embedding টেবিল নেই, কারণ RoPE ভেতরেই আছে!
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(embedding_dim, num_heads, max_seq_len, dropout)
            for _ in range(n_layers)
        ])

        self.final_norm = nn.RMSNorm(embedding_dim)
        self.brain_layer = nn.Linear(embedding_dim, vocab_size, bias=False)
        self.brain_layer.weight = self.token_embedding.weight # Weight Tying

    def forward(self, x, targets=None):
        x = self.dropout(self.token_embedding(x))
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
embedding_dim = 16
max_seq_len = 64
num_heads = 2
n_layers = 2

model = ModelSLM(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim, # head_dim হবে 16 / 2 = 8 
    num_heads=num_heads,
    n_layers=n_layers,
    max_seq_len=max_seq_len
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)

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
        print(f"\nTarget loss reached at Step {step}! Stopping early.")
        break

model.eval()
with torch.no_grad():
    test_1 = torch.tensor([[2, 3]], dtype=torch.long, device=device)
    test_2 = torch.tensor([[6, 4]], dtype=torch.long, device=device)
    print("\nমোট প্যারামিটার:", sum(p.numel() for p in model.parameters()))
    print("\n'আমি ভাত'-এর পর:", id_to_word[torch.argmax(model(test_1)[0][0, -1]).item()])
    print("'তুমি জল'-এর পর:", id_to_word[torch.argmax(model(test_2)[0][0, -1]).item()])


# ---- lesson 1----#
# ক্লাস ১: RotaryPositionalEmbedding (RoPE — শব্দের অবস্থান ঘোরানোর ঘড়ি)
# আগে আমরা আলাদা একটা টেবিল বানিয়ে পজিশনের সংখ্যা যোগ (+) করতাম। কিন্তু RoPE কোনো টেবিল বানায় না; সে ঘড়ির কাঁটার মতো প্রতিটি শব্দের 
# ভেক্টরকে তার অবস্থান অনুযায়ী একটি নির্দিষ্ট কোণে (Angle) ঘুরিয়ে (Rotate) দেয়।
    # --- 1 ---#
    # ক. __init__ (ঘড়ির কাঁটার গতি সেট করা):
    # class RotaryPositionalEmbedding(nn.Module):
    #     def __init__(self, head_dim, max_seq_len=2048, base=10000.0):
    #         super().__init__()

    # • head_dim: প্রতিটি হেডের ফিচার সংখ্যা (ধরা যাক 8)।
    # • base=10000.0: এটি ঘড়ির গতি নিয়ন্ত্রণের একটি ধ্রুবক সংখ্যা (আসল পেপার থেকে নেওয়া)।

    # inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    # • কী করছে? torch.arange(0, 8, 2) মানে `` (০ থেকে ৮ পর্যন্ত ২ ঘর পরপর)।
    # • কেন করছে? ঘড়িতে যেমন সেকেন্ডের কাঁটা দ্রুত ঘোরে আর ঘণ্টার কাঁটা ধীরে ঘোরে, তেমনি RoPE প্রথম জোড়া সংখ্যাকে দ্রুত ঘোরায় (কাছের শব্দ চেনার জন্য) 
    # আর শেষের জোড়াকে ধীরে ঘোরায় (দূরের শব্দ চেনার জন্য)। inv_freq হলো সেই ৪টি ঘূর্ণন গতি।

    # t = torch.arange(max_seq_len, dtype=torch.float)
    # freqs = torch.outer(t, inv_freq)
    # emb = torch.cat((freqs, freqs), dim=-1)
    # self.register_buffer("cos_cached", emb.cos())
    # self.register_buffer("sin_cached", emb.sin())
    # • t: 0 থেকে 2047 পর্যন্ত প্রতিটি পজিশনের নম্বর।
    # • torch.outer(t, inv_freq): প্রতিটি পজিশনের (t) সাথে ঘূর্ণন গতির (inv_freq) গুণ করে বের করে কোন পজিশনে কত ডিগ্রি কোণে ঘুরতে হবে।
    # • torch.cat((freqs, freqs), dim=-1): head_dim = 8-এর সাথে মিল রাখার জন্য ৪টি কোণকে কপি করে পাশাপাশি বসিয়ে ৮টি বানানো হলো (dim=-1 মানে শেষ ডাইমেনশনে জোড়া লাগানো)।
    # • cos_cached ও sin_cached: ত্রিকোণমিতির \(\cos \) এবং \(\sin \) মানগুলো আগে থেকেই হিসাব করে সেভ (register_buffer) রাখা হলো, 
    # যাতে বারবার হিসাব না করতে হয় (স্পিড বাড়ানোর জন্য)।

    # --- 2 --- #
    # খ. _rotate_half এবং forward (ভেক্টর ঘোরানো):
    #     def _rotate_half(self, x):
    #         x1, x2 = x.chunk(2, dim=-1)
    #         return torch.cat((-x2, x1), dim=-1)
    # • কী করছে? x.chunk(2, dim=-1) মানে ৮টি সংখ্যাকে সমান ২ টুকরো (x1 = প্রথম ৪টি, x2 = পরের ৪টি) করা। এরপর পরের টুকরোটির আগে মাইনাস 
    # বসিয়ে সামনে আনা ([-x2, x1])। 2D গ্রাফে কোনো বিন্দু (x, y)-কে ঘোরাতে গেলে ঠিক এই (-y, x) ফর্মুলাই লাগে!

    #     def forward(self, q, k):
    #         T = q.shape[2]
    #         cos = self.cos_cached[:T, :].unsqueeze(0).unsqueeze(0)
    #         sin = self.sin_cached[:T, :].unsqueeze(0).unsqueeze(0)
    #         q_rot = (q * cos) + (self._rotate_half(q) * sin)
    #         k_rot = (k * cos) + (self._rotate_half(k) * sin)
    #         return q_rot, k_rot
    # • T = q.shape: বর্তমান বাক্যে কয়টি শব্দ আছে (যেমন 2) তা নিল।
    # • .unsqueeze(0).unsqueeze(0): cos-এর শেপ ছিল (T, head_dim) (2D), কিন্তু q-এর শেপ (B, num_heads, T, head_dim) (4D)। 
    # দুটোর শেপ মেলানোর জন্য সামনে দুটি খালি ডাইমেনশন যোগ করে (1, 1, T, head_dim) বানানো হলো।
    # • (q * cos) + (self._rotate_half(q) * sin): এটিই হলো জ্যামিতির আসল রোটেশন ফর্মুলা! এটি Query এবং Key ভেক্টরকে পজিশন অনুযায়ী ঘুরিয়ে দেয়।

# ২. ক্লাস ২: MultiHeadAttention (Flash Attention + Multi-Head)
    # আগে আমরা Q, K, V-এর জন্য ৩টি আলাদা nn.Linear বানিয়েছিলাম। এখানে আরও অপ্টিমাইজড উপায়ে লেখা হয়েছে:
    #     self.qkv_proj = nn.Linear(embedding_dim, 3 * embedding_dim, bias=False)
    # • কেন 3 * embedding_dim? ৩টি আলাদা লেয়ার চালানোর চেয়ে ১টি বড় লেয়ার চালিয়ে একসাথে Q, K, V বের করলে GPU-তে ম্যাট্রিক্স গুণ অনেক দ্রুত হয়! 
    # পরে qkv.chunk(3, dim=-1) দিয়ে ১ ঝটকায় ৩ টুকরো করে নেওয়া হয়েছে।

    # out = F.scaled_dot_product_attention(
    #     q, k, v,
    #     attn_mask=None,
    #     dropout_p=self.dropout if self.training else 0.0,
    #     is_causal=True
    # )
    # • এটি কী এবং কেন সেরা? আগে আমরা হাতে লিখে Q @ K.transpose, masked_fill, softmax, attn_weights @ V—এই ৪টি লাইন লিখেছিলাম। 
    # PyTorch-এর F.scaled_dot_product_attention ওই ৪টি কাজকে একাই C++ এবং CUDA-র ভেতরে Flash Attention অ্যালগরিদমে করে!
    # • is_causal=True: এটি লিখলে আর আলাদা torch.triu মাস্ক বানাতে হয় না—সে নিজেই ভবিষ্যতের শব্দ ঢেকে দেয়।
    # • dropout_p=self.dropout if self.training else 0.0: Python-এর এক লাইনের if-else। মডেল যখন ট্রেনিং মোডে (model.train()) 
    # থাকবে তখন ড্রপআউট চলবে, আর টেস্ট মোডে (model.eval()) থাকলে ড্রপআউট 0.0 হয়ে যাবে।


# ৩. ক্লাস ৩: SwiGLUFeedForward (মডেলের চিন্তা করার স্মার্ট গেট)
    # পুরনো GELU-তে ডেটা সোজা এক রাস্তা দিয়ে যেত। কিন্তু আধুনিক SwiGLU-তে ডেটা ২টি রাস্তা দিয়ে যায়—একটি হলো Gate (দরজা), আরেকটি হলো Value (তথ্য)।
    #   hidden_dim = int((8 / 3) * embedding_dim)
    #   hidden_dim = max(8, (hidden_dim + 7) // 8 * 8)
    # • কেন (8 / 3)? সাধারণ FFN-এ ২টি ম্যাট্রিক্স থাকে এবং মাঝখানের সাইজ 4 * embedding_dim হয়। SwiGLU-তে যেহেতু ৩টি ম্যাট্রিক্স (gate_proj, up_proj, down_proj) 
    # আছে, তাই মোট প্যারামিটার সংখ্যা সমান রাখার জন্য 4-এর বদলে 8/3 (প্রায় 2.67 গুণ) নেওয়া হয়।
    # • (hidden_dim + 7) // 8 * 8 কেন? কম্পিউটার ও GPU-র হার্ডওয়্যার ৮-এর গুণিতক (8, 16, 24, 32...) সংখ্যা সবচেয়ে দ্রুত প্রসেস করে। 
    # এই অঙ্কটি যেকোনো সংখ্যাকে তার কাছের ৮-এর গুণিতকে রূপান্তর করে দেয়!

    # swish_gate = F.silu(self.gate_proj(x))
    # x = swish_gate * self.up_proj(x)
    # return self.dropout(self.down_proj(x))
    # কী ঘটছে? up_proj(x) তথ্য তৈরি করছে, আর F.silu(gate_proj(x)) একটি ছাঁকনি বা গেট হিসেবে কাজ করছে—অপ্রয়োজনীয় তথ্যকে 0 দিয়ে গুণ করে আটকে দিচ্ছে, 
    # আর দরকারি তথ্যকে সামনে পাঠাচ্ছে। এরপর down_proj(x) তথ্যটিকে আবার আগের সাইজে (embedding_dim) ফিরিয়ে আনছে।


# ৪. ক্লাস ৪ ও ৫: UltimateTransformerBlock এবং UltimateBengaliLM
# • nn.RMSNorm(embedding_dim): এটি ভেক্টরের সংখ্যাগুলোকে ব্যালেন্স করে। পুরনো LayerNorm-এ গড় (Mean) এবং ভ্যারিয়েন্স (Variance) দুটোই হিসাব করতে হতো; 
# RMSNorm গড় হিসাব বাদ দিয়ে সরাসরি Root Mean Square বের করে—ফলে অঙ্ক কম হয় এবং ট্রেনিং ১৫% দ্রুত হয়।
# • nn.ModuleList([... for _ in range(n_layers)]): Python-এর for লুপ চালিয়ে n_layers সংখ্যক TransformerBlock পরপর সাজানো হয়েছে। 
# আপনি n_layers=2 দিলে ২ তলা বিল্ডিং হবে, আর n_layers=24 দিলে ২৪ তলা বিশাল MLM হবে!

