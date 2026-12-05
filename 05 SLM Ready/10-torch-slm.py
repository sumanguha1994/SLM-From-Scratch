import os
import math
import json
import torch
import torch.nn as nn
import torch.nn.functional as F

# যদি পিসিতে 'regex' লাইব্রেরি থাকে তবে সেটি নেবে (বাংলা ইউনিকোডের জন্য সেরা), নাহলে বিল্ট-ইন 're' নেবে
try:
    import regex as re
    USE_REGEX_LIB = True
except ImportError:
    import re
    USE_REGEX_LIB = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =====================================================================
# ১. কার্পাথির minbpe (RegexTokenizer) — সরাসরি কোডের ভেতরে যুক্ত করা হলো
# =====================================================================
class RegexTokenizer:
    def __init__(self, pattern=None):
        self.pattern = pattern
        self.compiled_pattern = re.compile(pattern) if pattern else None
        self.merges = {} # (int, int) -> int
        self.vocab = {idx: bytes([idx]) for idx in range(256)} # int -> bytes

    def _get_stats(self, ids, counts=None):
        counts = {} if counts is None else counts
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    def _merge(self, ids, pair, idx):
        newids = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                newids.append(idx)
                i += 2
            else:
                newids.append(ids[i])
                i += 1
        return newids

    def train(self, text, vocab_size, verbose=False):
        assert vocab_size >= 256
        num_merges = vocab_size - 256

        # Regex প্যাটার্ন অনুযায়ী টেক্সটকে ছোট ছোট অংশে ভাগ করা
        text_chunks = re.findall(self.compiled_pattern, text) if self.compiled_pattern else [text]
        ids = [list(ch.encode("utf-8")) for ch in text_chunks]

        merges = {}
        vocab = {idx: bytes([idx]) for idx in range(256)}

        for i in range(num_merges):
            stats = {}
            for chunk_ids in ids:
                self._get_stats(chunk_ids, stats)
            if not stats:
                break
            pair = max(stats, key=stats.get)
            idx = 256 + i
            ids = [self._merge(chunk_ids, pair, idx) for chunk_ids in ids]
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
            if verbose:
                print(f"merge {i+1}/{num_merges}: {pair} -> {idx}")

        self.merges = merges
        self.vocab = vocab

    def _encode_chunk(self, text_bytes):
        ids = list(text_bytes)
        while len(ids) >= 2:
            stats = self._get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            idx = self.merges[pair]
            ids = self._merge(ids, pair, idx)
        return ids

    def encode(self, text):
        text_chunks = re.findall(self.compiled_pattern, text) if self.compiled_pattern else [text]
        ids = []
        for chunk in text_chunks:
            chunk_bytes = chunk.encode("utf-8")
            ids.extend(self._encode_chunk(chunk_bytes))
        return ids

    def decode(self, ids):
        part_bytes = [self.vocab[idx] for idx in ids]
        return b"".join(part_bytes).decode("utf-8", errors="replace")

    def save(self, file_prefix):
        model_file = file_prefix + ".model"
        data = {
            "pattern": self.pattern,
            "merges": {f"{p0},{p1}": idx for (p0, p1), idx in self.merges.items()}
        }
        with open(model_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, model_file):
        with open(model_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.pattern = data["pattern"]
        self.compiled_pattern = re.compile(self.pattern) if self.pattern else None
        self.merges = {}
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        for pair_str, idx in data["merges"].items():
            p0, p1 = map(int, pair_str.split(","))
            self.merges[(p0, p1)] = idx
            self.vocab[idx] = self.vocab[p0] + self.vocab[p1]

# বাস্তব প্রজেক্টে এখানে একটি বড় .txt ফাইল
bengali_corpus = """
আমি ভাত খাই। তুমি জল খাও। সে প্রতিদিন সকালে স্কুলে যায়।
বাংলা আমার মাতৃভাষা। আমি বাংলায় কথা বলতে ভালোবাসি।
আমাদের গ্রামের পাশে একটি সুন্দর নদী আছে। নদীর জল খুব ঠান্ডা।
তুমি কি আজ বাজারে যাবে? আমি বিকেলে তোমার সাথে দেখা করব।
বই পড়া একটি খুব ভালো অভ্যাস। প্রতিদিন নতুন কিছু শেখা উচিত।
""" * 20  # শেখানোর সুবিধার জন্য ডেটা একটু বাড়িয়ে নেওয়া হলো

# বাংলা ও ইংরেজি শব্দ, সংখ্যা এবং যতিচিহ্ন (।) আলাদা করার কাস্টম Regex প্যাটার্ন
if USE_REGEX_LIB:
    BENGALI_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)| ?[\u0980-\u09FF]+| ?\p{L}+| ?\p{N}+| ?[^\s\u0980-\u09FF\p{L}\p{N}]+|\s+(?!\S)|\s+"""
else:
    BENGALI_SPLIT_PATTERN = r""" ?[\u0980-\u09FF]+| ?[a-zA-Z]+| ?[0-9]+| ?[^\s\u0980-\u09FFa-zA-Z0-9]+|\s+"""


tokenizer = RegexTokenizer(pattern=BENGALI_SPLIT_PATTERN)

# ২৫৬টি বেসিক বাইট + নতুন মার্জ মিলে মোট ভোকাবুলারি সাইজ (আসল প্রজেক্টে 8000 বা 16000 রাখবেন)
vocab_size = 320
print("বাংলা টোকেনাইজার ট্রেনিং চলছে...")
if os.path.exists("bengali_tokenizer/bn_bpe.model"):
    tokenizer.load("bengali_tokenizer/bn_bpe.model")
else:
    tokenizer.train(bengali_corpus, vocab_size=vocab_size, verbose=False)
    os.makedirs("bengali_tokenizer", exist_ok=True)
    tokenizer.save("bengali_tokenizer/bn_bpe")

# ভবিষ্যতে ব্যবহারের জন্য টোকেনাইজার সেভ করা (Hugging Face-এ আপলোডের জন্য লাগবে)
os.makedirs("bengali_tokenizer", exist_ok=True)
tokenizer.save("bengali_tokenizer/bn_bpe")

# পুরো টেক্সটকে টোকেন ID-তে রূপান্তর
data = torch.tensor(tokenizer.encode(bengali_corpus), dtype=torch.long)
print(f"মোট টোকেন সংখ্যা: {len(data)}, ভোকাবুলারি সাইজ: {vocab_size}")

# ব্যাচ তৈরি করার ফাংশন (Dataset Loader)
def get_batch(data_tensor, batch_size, block_size):
    ix = torch.randint(len(data_tensor) - block_size, (batch_size,))
    x = torch.stack([data_tensor[i : i + block_size] for i in ix])
    y = torch.stack([data_tensor[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

# =====================================================================
# ২. আল্টিমেট SOTA আর্কিটেকচার (RoPE + GQA + SwiGLU + RMSNorm + Init)
# =====================================================================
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
        T = q.shape[2]
        cos = self.cos_cached[:T, :].unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[:T, :].unsqueeze(0).unsqueeze(0)
        return (q * cos) + (self._rotate_half(q) * sin), (k * cos) + (self._rotate_half(k) * sin)

class GroupedQueryAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads, num_kv_heads, max_seq_len, dropout=0.1):
        super().__init__()
        assert embedding_dim % num_heads == 0
        assert num_heads % num_kv_heads == 0
        
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_rep = num_heads // num_kv_heads  # কয়টি Q হেড মিলে ১টি K/V শেয়ার করবে
        self.head_dim = embedding_dim // num_heads
        self.dropout = dropout

        self.q_proj = nn.Linear(embedding_dim, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(embedding_dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(embedding_dim, num_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.rope = RotaryPositionalEmbedding(self.head_dim, max_seq_len)

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # RoPE প্রয়োগ
        q, k = self.rope(q, k)

        # GQA: K এবং V হেডগুলোকে Q-এর সমান সংখ্যক বার রিপিট করা
        if self.num_rep > 1:
            k = k.repeat_interleave(self.num_rep, dim=1)
            v = v.repeat_interleave(self.num_rep, dim=1)

        # Flash Attention
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True
        )
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)

class SwiGLUFeedForward(nn.Module):
    def __init__(self, embedding_dim, dropout=0.1):
        super().__init__()
        hidden_dim = max(8, (int((8 / 3) * embedding_dim) + 7) // 8 * 8)
        self.gate_proj = nn.Linear(embedding_dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(embedding_dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, embedding_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))

class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, num_kv_heads, max_seq_len, dropout=0.1):
        super().__init__()
        self.norm1 = nn.RMSNorm(embedding_dim)
        self.attn = GroupedQueryAttention(embedding_dim, num_heads, num_kv_heads, max_seq_len, dropout)
        self.norm2 = nn.RMSNorm(embedding_dim)
        self.ffn = SwiGLUFeedForward(embedding_dim, dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

class ModelSLM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, num_heads, num_kv_heads, n_layers, max_seq_len, dropout=0.1):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(embedding_dim, num_heads, num_kv_heads, max_seq_len, dropout)
            for _ in range(n_layers)
        ])

        self.final_norm = nn.RMSNorm(embedding_dim)
        self.brain_layer = nn.Linear(embedding_dim, vocab_size, bias=False)
        self.brain_layer.weight = self.token_embedding.weight  # Weight Tying

        # অ্যাডভান্সড প্রো-ফিচার: কাস্টম Weight Initialization
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x, targets=None):
        x = self.dropout(self.token_embedding(x))
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        logits = self.brain_layer(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    # =====================================================================
    # ৩. Auto-regressive Text Generation (Temperature + Top-K Sampling)
    # =====================================================================
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=20):
        self.eval()
        for _ in range(max_new_tokens):
            # বাক্য যদি max_seq_len-এর চেয়ে বড় হয়, তবে শেষের অংশটুকু কেটে নেওয়া
            idx_cond = idx[:, -self.max_seq_len:]
            logits, _ = self(idx_cond)
            
            # একদম শেষ টোকেনের প্রেডিকশন নেওয়া ও Temperature দিয়ে ভাগ করা
            logits = logits[:, -1, :] / temperature
            
            # Top-K Filtering: সবচেয়ে সম্ভাবনাময় K-টি টোকেন রেখে বাকিগুলো -inf করা
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
                
            probs = F.softmax(logits, dim=-1)
            # র‍্যান্ডমলি কিন্তু সম্ভাবনা অনুযায়ী পরের টোকেন বেছে নেওয়া (Multinomial Sampling)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx

block_size = 32
batch_size = 16
max_steps = 300
learning_rate = 3e-3

model = ModelSLM(
    vocab_size=vocab_size,
    embedding_dim=64,    # head_dim = 64 // 4 = 16 (জোড় সংখ্যা)
    num_heads=4,         # Q-এর জন্য ৪টি হেড
    num_kv_heads=2,      # K এবং V-এর জন্য ২টি হেড (GQA)
    n_layers=3,
    max_seq_len=block_size,
    dropout=0.1
).to(device)

print(f"মডেলের মোট প্যারামিটার: {sum(p.numel() for p in model.parameters())}")

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
# অ্যাডভান্সড প্রো-ফিচার: Cosine Learning Rate Scheduler
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps, eta_min=1e-4)

model.train()
for step in range(max_steps):
    xb, yb = get_batch(data, batch_size, block_size)
    optimizer.zero_grad()
    logits, loss = model(xb, yb)
    loss.backward()

    # অ্যাডভান্সড প্রো-ফিচার: Gradient Clipping (ট্রেনিং ক্র্যাশ আটকায়)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    scheduler.step()
    if step % 50 == 0 or step == max_steps - 1:
        print(f"Step {step:3d} | Loss: {loss.item():.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")

torch.save(model.state_dict(), "bengali_slm.pt")

# ৫. এবার মডেলকে দিয়ে নতুন বাংলা বাক্য লেখানো যাক!
prompt = "আমি ভাত"
input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
generated_ids = model.generate(input_ids, max_new_tokens=25, temperature=0.7, top_k=10)
output_text = tokenizer.decode(generated_ids[0].tolist())

print("\n--- জেনারেট করা বাংলা টেক্সট ---")
print("প্রম্পট:", prompt)
print("মডেলের লেখা:", output_text)