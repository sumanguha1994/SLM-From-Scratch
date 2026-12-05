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
    
# model class#
class ModelSLM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, max_seq_len, dropout=0.1):
        super().__init__() # pytorch ke janalam je atai asol nural network #
        self.embedding = PositionalEmbedding(vocab_size, embedding_dim, max_seq_len, dropout)
        self.brain_layer = nn.Linear(in_features=embedding_dim, out_features=vocab_size, bias=False)
        self.brain_layer.weight = self.embedding.token_embedding.weight

    def forward(self, x, targets=None):
        x = self.embedding(x) # Shape: (batch_size, seq_len, embedding_dim)
        logits = self.brain_layer(x) # Shape: (batch_size, seq_len, vocab_size)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            # loss_fn = nn.CrossEntropyLoss(ignore_index=0)
            # loss = loss_fn(logits.view(B * T, C), targets.view(B * T))

            #বারবার অবজেক্ট না বানিয়ে সরাসরি F.cross_entropy ব্যবহার
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T), ignore_index=0)

        return logits, loss

vocab = {"<PAD>": 0, "<UNK>": 1, "আমি": 2, "ভাত": 3, "জল": 4, "খাই": 5}
id_to_word = {v: k for k, v in vocab.items()}
vocab_size = len(vocab)
embedding_dim = 6
max_seq_len = 10

# মডেল তৈরি
model = ModelSLM(vocab_size, embedding_dim, max_seq_len).to(device)  # to(device)=> GPU বা CPU তে স্থানান্তর
# অপটিমাইজার তৈরি (Learning Rate = 0.05)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.05) # lr=10.0 দিলে মডেলের ওয়েটগুলো এত বড় লাফ দেবে যে লস কমার বদলে বেড়ে Loss: NaN (Not a Number) হয়ে পুরো ট্রেনিং ক্র্যাশ করবে (একে Exploding Gradients বলে)।

# ইনপুট এবং টার্গেট: (batch_size=1, seq_len=2) 2D হতে হবে | ইনপুট ও টার্গেট ডেটাকেও একই ডিভাইসে (.to(device)) পাঠানো হলো
inputs = torch.tensor([[2, 3]], dtype=torch.long, device=device)   # "আমি ভাত"
targets = torch.tensor([[3, 5]], dtype=torch.long, device=device)  # "ভাত খাই"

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
# --- test type with one word --- #
#     test_inputs = torch.tensor([[2]], dtype=torch.long)  # "আমি"
#     predicted_logits = model(test_inputs)
#     last_word_logits = predicted_logits[0]
#     predicted_id = torch.argmax(last_word_logits, dim=-1).item()  # সর্বোচ্চ স্কোরের টোকেন আইডি

# print("ami r next word:", id_to_word[predicted_id])  # "ami" এর পরের শব্দ অনুমান

# # --- test type with two word --- #
#     test_inputs = torch.tensor([[2, 3]], dtype=torch.long)  # "আমি ভাত"
#     predicted_logits, _ = model(test_inputs) # ModelSLM ক্লাস (logits, loss) দুটি জিনিস রিটার্ন করে #
#     last_word_logits = predicted_logits[0, -1]  # [0, -1] মানে: প্রথম বাক্যের (0), একদম শেষ শব্দের (-1) প্রেডিকশন স্কোর
#     predicted_id = torch.argmax(last_word_logits, dim=-1).item()

# print("ami vat r next word:", id_to_word[predicted_id])  # "ami vat" এর পরের শব্দ অনুমান

# --- test type with two word --- #
    test_inputs = torch.tensor([[2, 3]], dtype=torch.long)  # "আমি ভাত"
    test_targets = torch.tensor([[3, 5]], dtype=torch.long, device=device)
    predicted_logits, test_loss = model(test_inputs, test_targets) # ModelSLM ক্লাস (logits, loss) দুটি জিনিস রিটার্ন করে #

    probs = torch.softmax(predicted_logits, dim=-1)
    pred_ids = torch.argmax(probs, dim=-1)
    pred_words = [id_to_word[idx.item()] for idx in pred_ids[0]]

    last_word_logits = predicted_logits[0, -1]  # [0, -1] মানে: প্রথম বাক্যের (0), একদম শেষ শব্দের (-1) প্রেডিকশন স্কোর
    predicted_id = torch.argmax(last_word_logits, dim=-1).item()

print("\nnew errors count (Loss):", round(test_loss.item(), 4)) # test_loss মাপার জন্য model(test_inputs, test_targets)-এ test_targets পাঠানো হয়েছে, নাহলে test_loss-এর মান None আসত।)
print("model's predicted words:", pred_words)
print("ami vat r next word:", id_to_word[predicted_id])  # "ami vat" এর পরের শব্দ অনুমান