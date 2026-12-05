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

# ModelSLM (Embedding -> Self-Attention -> Brain Layer)
class ModelSLM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, num_heads, max_seq_len, dropout=0.1):
        super().__init__()
        self.embedding = PositionalEmbedding(vocab_size, embedding_dim, max_seq_len, dropout)

        self.norm = nn.LayerNorm(embedding_dim)
        self.attention = MultiHeadAttention(embedding_dim, num_heads, max_seq_len, dropout)

        self.brain_layer = nn.Linear(in_features=embedding_dim, out_features=vocab_size, bias=False)
        self.brain_layer.weight = self.embedding.token_embedding.weight

    def forward(self, x, targets=None):
        x = self.embedding(x)
        x = x + self.attention(self.norm(x))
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

# embedding_dim=8 দিয়েছি যাতে num_heads=2 দিয়ে সমানভাবে ভাগ করা যায় (8 / 2 = 4)
model = ModelSLM(
    vocab_size=len(vocab), 
    embedding_dim=embedding_dim, 
    num_heads=num_heads, 
    max_seq_len=max_seq_len
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)

inputs = torch.tensor([[2, 3], [6, 4]], dtype=torch.long, device=device)  # "আমি ভাত", "তুমি জল"
targets = torch.tensor([[3, 5], [4, 7]], dtype=torch.long, device=device) # "ভাত খাই", "জল খাও"

model.train()
for step in range(100):
    optimizer.zero_grad()
    logits, loss = model(inputs, targets)
    loss.backward()
    optimizer.step()

    if step % 20 == 0:
            print(f"Step {step}, Loss: {loss.item():.4f}")

model.eval()
with torch.no_grad():
    test_1 = torch.tensor([[2, 3]], dtype=torch.long, device=device)
    test_2 = torch.tensor([[6, 4]], dtype=torch.long, device=device)
    print("'আমি ভাত'-এর পর:", id_to_word[torch.argmax(model(test_1)[0][0, -1]).item()])
    print("'তুমি জল'-এর পর:", id_to_word[torch.argmax(model(test_2)[0][0, -1]).item()])

# ------ Q1 ------ #
# Python + PyTorch-এর মূল রহস্য (__init__ বনাম forward)
# Node.js / PHP-এর সাথে তুলনা করে বুঝুন:

# • __init__ (Constructor): PHP-তে যেমন __construct() বা JS-এ constructor() থাকে, Python-এ সেটাই __init__। 
# যখন আপনি self.embedding = PositionalEmbedding(...) লিখলেন, তখন আপনি আসলে একটি Object (মেশিন) তৈরি করলেন 
# এবং vocab_size, embedding_dim ইত্যাদি মেশিনের ভেতরে (self.token_embedding হিসেবে) স্থায়ীভাবে সেট করে রাখলেন।

# • forward(self, x) (Execution): PyTorch-এ nn.Module ক্লাসের ভেতরে এমন ম্যাজিক লেখা আছে যে, আপনি যখন অবজেক্টটিকে 
# ফাংশনের মতো কল করেন (self.embedding(x)), তখন PyTorch ভেতরে ভেতরে অটোমেটিক self.embedding.forward(x) চালিয়ে দেয়!

# • শুধু x কেন? মেশিন তো আগেই বানানো হয়ে গেছে (__init__-এ), এখন শুধু কাঁচামাল (x বা বাক্য) মেশিনের ভেতরে ঢোকাচ্ছেন, তাই শুধু x লাগছে।

# ------ Q2 ------ #
# nn.Linear(embedding_dim, embedding_dim)—দুটোই embedding_dim কেন? num_heads বা max_seq_len নয় কেন?

# • nn.Linear(in_features, out_features) শুধু শেষের ডাইমেনশন (প্রতিটি শব্দের ফিচার সংখ্যা) নিয়ে কাজ করে।
# • আপনার প্রতিটি শব্দ embedding_dim (যেমন 8) সংখ্যার একটি ভেক্টর।
# • আমরা চাই প্রতিটি শব্দের ওই 8টি সংখ্যাকে রূপান্তর করে নতুন 8টি সংখ্যার Query, Key, এবং Value বানাতে (যাতে পরে সেটিকে num_heads দিয়ে ভাগ করা যায়)।
# • তাই ইনপুটও 8 (embedding_dim), আউটপুটও 8 (embedding_dim)। max_seq_len হলো বাক্যের দৈর্ঘ্য, যা Linear লেয়ারের জানার কোনো দরকারই নেই।

# ------ Q3 ------ #
# torch.triu এবং torch.ones(max_seq_len, max_seq_len) কী জিনিস?

# ধরা যাক max_seq_len = 4 (বাক্যে সর্বোচ্চ ৪টি শব্দ থাকতে পারে)।
# 1. torch.ones(4, 4, dtype=torch.bool): এটি একটি 4 × 4 বর্গাকার টেবিল (Matrix) বানায়, যার সবগুলো ঘর True।
# 	• দুটোই max_seq_len কেন? কারণ ৪টি শব্দের সাথে ওই ৪টি শব্দেরই তুলনা হবে (Row = ৪টি শব্দ, Column = ৪টি শব্দ)।
# 2. torch.triu(..., diagonal=1): triu মানে Triangle Upper (ওপরের ত্রিভুজ)। diagonal=1 মানে মাঝখানের কোণাকুণি লাইনের (Main Diagonal) 
# ওপরের ঘরগুলো True রাখো, আর বাকি সব False করে দাও। দেখতে ঠিক এমন হয়:
#          শব্দ-১   শব্দ-২   শব্দ-৩   শব্দ-৪
# শব্দ-১ [ False,   True,    True,    True ]  <-- ১ম শব্দ ২, ৩, ৪ নম্বর শব্দ দেখতে পাবে না (True মানে ঢাকা)
# শব্দ-২ [ False,  False,    True,    True ]  <-- ২য় শব্দ শুধু ১ ও ২ দেখবে, ৩ ও ৪ দেখতে পাবে না
# শব্দ-৩ [ False,  False,   False,    True ]  <-- ৩য় শব্দ ১, ২, ৩ দেখবে, ৪ দেখতে পাবে না
# শব্দ-৪ [ False,  False,   False,   False ]  <-- ৪র্থ শব্দ সব দেখতে পাবে

# ------ Q4 ------ #
# batch_size, seq_len = x.size() কোথা থেকে এলো?

# • Python-এ একে বলে Tuple Unpacking (JS-এ Array Destructuring: const [batchSize, seqLen] = x.size()-এর মতো)।
# • আপনার ইনপুট x হলো একটি 2D টেবিল, যেমন [[2, 3], [6, 4]]। এখানে ২টি বাক্য আছে এবং প্রতিটি বাক্যে ২টি করে শব্দ আছে।
# • তাই x.size() (বা x.shape) রিটার্ন করে (2, 2)।
# • batch_size, seq_len = x.size() লিখলে প্রথম 2 চলে যায় batch_size ভেরিয়েবলে, আর দ্বিতীয় 2 চলে যায় seq_len ভেরিয়েবলে!
# • আর MultiHeadAttention-এ x-এর শেপ 3D (2, 2, 8) হওয়ায় আমরা ৩টি ভেরিয়েবল নিয়েছি: B, T, C = x.shape (B=Batch, T=Time/Seq_len, C=Channels/Embedding_dim)।

# ------ Q5 ------ #
# @ চিহ্নটি কী? (Q @ K.transpose(-2, -1))
# • Python ও PyTorch-এ @ মানে হলো Matrix Multiplication (ম্যাট্রিক্স গুণ)।
# • কেন K.transpose(-2, -1) করলাম? ধরুন Q-এর আকার (4টি শব্দ, 4টি ফিচার) এবং K-এর আকারও (4টি শব্দ, 4টি ফিচার)। 
# ম্যাট্রিক্স গুণের নিয়মে (4, 4)-এর সাথে (4, 4) গুণ করে প্রতিটি শব্দের সাথে প্রতিটি শব্দের মিল বের করতে হলে K-এর শেষ দুটি ডাইমেনশন (-2 এবং -1) উল্টে দিতে হয়।

# ১. ধরুন আমাদের কাছে ২টি শব্দ আছে: "আমি" এবং "ভাত"
# প্রতিটি শব্দের ৩টি করে বৈশিষ্ট্য (Feature) বা নম্বর আছে।
# • Q (প্রশ্নকারী শব্দ):
# 	• আমি = (1, 2, 3)
# 	• ভাত = (4, 5, 6)
# • K (উত্তরদাতা শব্দ):
# 	• আমি = (1, 2, 3)
# 	• ভাত = (4, 5, 6)
# আমরা বের করতে চাই: "আমি" শব্দের সাথে "ভাত" শব্দের মিল কত?

# ২. মিল বের করার সহজ নিয়ম (Dot Product)
# দুটি শব্দের মিল বের করার নিয়ম হলো: প্রথম নম্বরের সাথে প্রথম নম্বর, দ্বিতীয়টির সাথে দ্বিতীয়টি, এবং তৃতীয়টির সাথে তৃতীয়টি গুণ করে যোগ করা।
# যেমন, "আমি" (1, 2, 3) এবং "ভাত" (4, 5, 6)-এর মিল:
# (1 × 4) + (2 × 5) + (3 × 6) = 4 + 10 + 18 = 32

# ৩. কম্পিউটার কীভাবে গুণ করে? (মূল সমস্যা এখানেই!)
# কম্পিউটার যখন ম্যাট্রিক্স গুণ (@) করে, তখন তার একটি কঠোর নিয়ম আছে:
# কম্পিউটার সবসময় বাম দিকের শোয়ানো লাইন (Row)-এর সাথে ডান দিকের দাঁড়ানো লাইন (Column) গুণ করে।
# কিন্তু দেখুন আমাদের Q এবং K এখন কীভাবে আছে:
# Q (বাম দিকে - শোয়ানো):             K (ডান দিকে - এটিও শোয়ানো!):
# আমি:  1   2   3                    আমি:  1   2   3
# ভাত:  4   5   6                    ভাত:  4   5   6

# এখন যদি আপনি transpose না করে সরাসরি গুণ করেন, তবে কম্পিউটার ভুল করে Q-এর "আমি" (1, 2, 3)-এর সাথে 
# K-এর দাঁড়ানো কলাম (1, 4)-কে গুণ করতে যাবে! যা সম্পূর্ণ ভুল (কারণ 1 হলো "আমি"-র ফিচার, আর 4 হলো "ভাত"-এর ফিচার)।

# ৪. সমাধান: K.transpose(-2, -1) (K-কে কাত করে দাঁড় করানো)
# transpose(-2, -1) করার অর্থ হলো K-এর শোয়ানো শব্দগুলোকে ঘুরিয়ে ওপর-নিচে দাঁড় করিয়ে দেওয়া।
# দেখুন ঘোরানোর পর কেমন হলো:
# আগে K যেমন ছিল (শোয়ানো):           transpose করার পর K (দাঁড়ানো):

# আমি:  1   2   3                    আমি   ভাত
# ভাত:  4   5   6          --->       1     4
#                                     2     5
#                                     3     6

# ৫. এবার জাদু দেখুন (Q @ K_transposed):
# এখন কম্পিউটারের নিয়ম অনুযায়ী বামের শোয়ানো লাইন গিয়ে ডানের দাঁড়ানো লাইনের সাথে একদম ঠিকঠাক মিলে যাবে!
#    Q (শোয়ানো)                 K_transposed (দাঁড়ানো)

#                              আমি    ভাত
# আমি:  1   2   3      ×        1      4
# ভাত:  4   5   6               2      5
#                               3      6
# এবার গুণ করুন:
# 1. Q-এর "আমি" (1, 2, 3) গিয়ে K-এর ১ম দাঁড়ানো কলাম "আমি" (1, 2, 3)-এর সাথে গুণ হয়ে "আমি-আমি"-র মিল বের করবে।
# 2. এরপর Q-এর "আমি" (1, 2, 3) গিয়ে K-এর ২য় দাঁড়ানো কলাম "ভাত" (4, 5, 6)-এর সাথে গুণ হয়ে "আমি-ভাত"-এর মিল বের করবে!

# এক কথায় মনে রাখার সূত্র:
# • Q থাকে শোয়ানো (বাম থেকে ডানে)।
# • K-ও শুরুতে শোয়ানো থাকে, তাই transpose করে তাকে দাঁড় করানো হয় (ওপর থেকে নিচে), যাতে বামের শোয়ানো শব্দের সাথে ডানের দাঁড়ানো শব্দ মুখোমুখি গুণ হতে পারে।

# ------ Q6 ------ #
# scores.masked_fill(self.mask[:T, :T], float('-inf')) কেন করলাম?
# • আগের ধাপে আমরা সব শব্দের সাথে সব শব্দের মিলের স্কোর (scores) বের করে ফেলেছি। এখন সমস্যা হলো ১ম শব্দ "আমি"-এর কাছে ৩য় শব্দ "খাই"-এর স্কোরও চলে এসেছে!
# • মডেল যেন ভবিষ্যতের শব্দ দেখে নকল করতে না পারে, তাই self.mask[:T, :T] টেবিলে যেখানে যেখানে True আছে (ওপরের ত্রিভুজ), সেই জায়গাগুলোর স্কোর জোর করে -inf (মাইনাস অসীম) বসানো হলো।
# • পরের লাইনেই যখন F.softmax(scores) চালানো হয়, অঙ্কের নিয়মে (e^infty = 0) হয়ে যায়! অর্থাৎ ভবিষ্যতের শব্দের ওপর মনোযোগ একদম ০% হয়ে গেল।

# ------ Q7 ------ #
# .view(), .transpose(), .contiguous() কেন?
# ধরুন আপনার কাছে একটি ৮ ইঞ্চি লম্বা রুটি (C = 8) আছে, এবং ২ জন মানুষ (num_heads = 2) খাবে:
# 1. .view(B, T, 2, 4): ৮ ইঞ্চি রুটিটিকে কেটে ২ টুকরো করলেন, প্রতি টুকরো ৪ ইঞ্চি (head_dim = 4)।
# 2. .transpose(1, 2): ২ জন মানুষের প্লেট আলাদা করে দিলেন, যাতে তারা একে অপরের সাথে ধাক্কা না খেয়ে নিজ নিজ রুটি খায় (Parallel হিসাব করে)।
# 3. .transpose(1, 2).contiguous().view(B, T, 8): হিসাব শেষে ২ জনের ফলাফল আবার একসাথে জোড়া লাগিয়ে আগের ৮ ইঞ্চি আকারে ফিরিয়ে আনলেন। 
# 4. .contiguous() শুধু কম্পিউটারের RAM-এ ডেটাগুলোকে পাশাপাশি সাজিয়ে দেয়, নাহলে .view() এরর দেয়।

# ------ TIPS ------ #
# খাতায় বা কোডে স্ক্র্যাচ থেকে Transformer লিখতে গেলে শুধু এই ৪টি শেপ পরিবর্তন মনে রাখলেই আর কোনোদিন ভুল হবে না:
# 1. ইনপুট x ঢুকবে: (B, T)
# 2. Embedding-এর পর হবে: (B, T, C)
# 3. Attention ও FFN-এর ভেতর দিয়ে যাবে, শেপ একই থাকবে: (B, T, C)
# 4. একদম শেষে brain_layer (Linear)-এর পর হবে: (B, T, vocab_size)
