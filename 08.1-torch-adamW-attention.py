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
    
# Self-Attention লেয়ার (মডেলের আসল মস্তিষ্ক) | Single-Head Attention (অর্থাৎ এখানে num_heads = 1)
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
        mask = torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("mask", mask)

    def forward(self, x):
        B, T, C = x.shape # Batch, Seq_len, Embedding_dim

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Q এবং K-এর মধ্যে মিল (Attention Score) হিসাব ও স্কেলিং #
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(C)

        # ভবিষ্যতের শব্দগুলোর স্কোর -inf (infinity) করে দেওয়া (যাতে Softmax করলে 0 হয়ে যায়)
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

# ----- defination | why && how to use  ----- #
# --------- class SelfAttention(nn.Module) -------#
    # "আমি ভাত খাই" (এখানে ৩টি শব্দ আছে, তাই T = 3)।

    # ১. Query, Key, Value (self.query, self.key, self.value)
    # প্রতিটি শব্দের ভেক্টর (x) থেকে ৩টি আলাদা রূপ তৈরি করে।
    # ex: "খাই" শব্দটি ভাবছে—"আমি তো একটা কাজ (Verb), কিন্তু আমাকে কে করছে আর কী খাচ্ছে?"
    # • Query (Q): "খাই" শব্দের প্রশ্ন ("কর্তা ও কর্ম কে?")।
    # • Key (K): "আমি" বলছে "আমি কর্তা", "ভাত" বলছে "আমি খাবার"।
    # • Value (V): প্রতিটি শব্দের আসল অর্থ বা তথ্য।

    # ২. scores = (Q @ K.transpose(-2, -1)) / math.sqrt(C)transpose 
    # এখানে দুটি কাজ একসাথে হচ্ছে:
    # 1. Q @ K.transpose(-2, -1) (Dot Product)
    # প্রতিটি শব্দের প্রশ্ন (Q)-এর সাথে বাকি সব শব্দের পরিচয় (K) গুণ করে একটি স্কোর টেবিল বানায় (যার আকার 3 × 3)। যার সাথে যার সম্পর্ক বেশি, তার স্কোর তত বড় হয়।
    # • transpose(-2, -1) কেন? ম্যাট্রিক্স গুণের নিয়ম হলো (3, 6)-এর সাথে (3, 6) গুণ করা যায় না; দ্বিতীয়টিকে উল্টে (6, 3) বানাতে হয়, তবেই গুণফল (3, 3) আসে।
    # 2. / math.sqrt(C) (Scaling বা ভাগ করা)
    # C (embedding_dim) বড় হলে গুণফলের সংখ্যাগুলো অনেক বড় হয়ে যায় (যেমন 50 বা 100)।
    # না করলে কী হতো: Softmax-এ বড় সংখ্যা ঢুকলে একজনের সম্ভাবনা 1.0 (১০০%) আর বাকি সবার 0.0 হয়ে যায়। ফলে মডেল নতুন কিছু শেখা বন্ধ করে দেয় (Gradient Vanishing)। ভাগ করে দিলে সংখ্যাগুলো ছোট ও শান্ত থাকে।

    # 3. mask এবং scores.masked_fill(...) (ভবিষ্যৎ লুকানো)
    # "আমি ভাত খাই" শেখার সময়, "আমি" শব্দটি যেন আগেভাগেই "ভাত" বা "খাই" দেখে না ফেলে (নকল না করে), তাই পরের শব্দগুলোর স্কোর -inf (মাইনাস অসীম) করে দেওয়া হয়।
    # না করলে কী হতো: মডেল উত্তর আগেই দেখে ফেলত এবং পরীক্ষার হলে (নতুন বাক্য লেখার সময়) কিছুই লিখতে পারত না।

    # 4. attn_weights = F.softmax(scores, dim=-1)
    # কী করে: স্কোরগুলোকে শতাংশে (%) রূপান্তর করে। যেমন "খাই" শব্দটি দেখল:
    # 	"আমি"-এর ওপর ৪০% মনোযোগ (0.40)
    # 	"ভাত"-এর ওপর ৫০% মনোযোগ (0.50)
    #   নিজের ওপর ১০% মনোযোগ (0.10) 
    # 	(আর যেসব জায়গায় -inf বসানো হয়েছিল, Softmax সেগুলোকে একদম 0.00 করে দেয়!)

    # 5. out = attn_weights @ V (তথ্য সংগ্রহ)
    # কী করে: ওই শতাংশ (%) অনুযায়ী সব শব্দের Value (V) মিশিয়ে "খাই" শব্দের জন্য একটি নতুন, বুদ্ধিমান ভেক্টর তৈরি করে।
    # ফল: এখন "খাই" ভেক্টরের ভেতরে শুধু "খাই"-এর অর্থ নেই, বরং "আমি" এবং "ভাত"-এর তথ্যও মিশে গেছে!

    # 6. self.out_proj(out) (Output Projection)
    # কী করে: সব তথ্য মেশানোর পর সেটিকে আবার সুন্দরভাবে গুছিয়ে পরের লেয়ারে পাঠানোর উপযোগী করে।
    # না করলে কী হতো: এক হেডের (Single Head) ক্ষেত্রে এটি না দিলেও কোড চলত, কিন্তু Multi-Head Attention-এ একাধিক চোখের তথ্য একসাথে মেশানোর জন্য এই লেয়ারটি অপরিহার্য।

    ##### Q আর K মেপে ঠিক করে কার দিকে কত % তাকাবে (attn_weights), ভবিষ্যৎ লুকিয়ে রাখে (mask), আর সেই % অনুযায়ী V থেকে তথ্য নিয়ে নিজেকে আপডেট করে (out)। #####


# --------- class ModelSLM(nn.Module) ------- #
    # ModelSLM-এর forward() ফাংশনে ডেটা ঠিক একটি পাইপলাইনের মতো এক ধাপ থেকে পরের ধাপে যাচ্ছে:
    # ইনপুট শব্দ (x): [2, 3] ("আমি ভাত")  ---> Shape: (B, T)
    # ১. self.embedding(x)
    # শব্দের অর্থ + পজিশন যোগ হলো       ---> Shape: (B, T, C)

    # ২. self.norm(x) (LayerNorm)       
    # সংখ্যাগুলোকে ব্যালেন্স করা হলো  

    # ৩. self.attention(...)        
    # আগের শব্দের সাথে সম্পর্ক খুঁজল

    ##### 1 + 2 + 3 ---> (Residual Connection: আসল তথ্য আলাদা করে রাখা হলো) #####
    ##### 3 no theke (x + attention_output) at pelam #####

    # ৪. নতুন বুদ্ধিমান ভেক্টর (x)        ---> Shape: (B, T, C)

    # ৫. self.brain_layer(x)
    # পরের শব্দের স্কোর বের হলো        ---> Shape: (B, T, vocab_size)

    ##### IMP #####
    # 1. self.norm = nn.LayerNorm(embedding_dim) (বা nn.RMSNorm)
    # SelfAttention-এ পাঠানোর ঠিক আগে ব্যবহার করা হয়েছে। এটি ভেক্টরের সংখ্যাগুলোকে একটি নির্দিষ্ট গড় (Mean 0) ও স্কেলে নিয়ে আসে, যাতে ট্রেনিংয়ের সময় সংখ্যাগুলো অস্বাভাবিক বড় বা ছোট না হয়ে যায়।
    # না দিলে কী হবে: লেয়ার বাড়ার সাথে সাথে সংখ্যাগুলো বিস্ফোরিত হয়ে (Exploding Gradients) লস NaN হয়ে যাবে এবং মডেল শেখা বন্ধ করে দেবে।

    # 2. x = x + self.attention(...) (Residual / Skip Connection)
    # SelfAttention থেকে পাওয়া নতুন তথ্যের সাথে, এম্বেডিং থেকে আসা আসল তথ্য (x) যোগ করা হয়েছে।
    # না দিলে কী হবে: Attention লেয়ার তথ্য প্রসেস করতে গিয়ে শব্দের মূল পরিচয়টাই (যেমন শব্দটি যে "আমি" ছিল) ভুলে যেতে পারে! + x থাকার কারণে মডেল পুরনো তথ্য মনে রেখে তার সাথে নতুন প্রসঙ্গ যোগ করতে পারে।

    # 3. self.register_buffer("mask", mask)
    # SelfAttention-এর __init__-এ ব্যবহার করা হয়েছে। এটি PyTorch-কে বলে দেয় যে mask কোনো শেখার মতো ওয়েট (Parameter) নয়, বরং একটি স্থির টেবিল—তবে model.to(device) চালালে যেন এটিও মডেলের সাথে GPU-তে চলে যায়।
    # না দিলে কী হবে: মডেল GPU-তে চলে যাবে, কিন্তু mask CPU-তেই পড়ে থাকবে এবং forward() চলার সময় ডিভাইস মিসম্যাচ এরর দেবে।
