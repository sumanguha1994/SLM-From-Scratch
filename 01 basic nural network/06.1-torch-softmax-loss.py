import math
import torch
import torch.nn as nn

# পজিশনাল এম্বেডিং লেয়ার | শব্দের অর্থ ও অবস্থান চেনার মেশিন
# এই ক্লাসের কাজ হলো প্রতিটি শব্দকে সংখ্যার ভেক্টরে রূপান্তর করা এবং বাক্যে সে কত নম্বরে বসেছে তা যোগ করা।
class PositionalEmbedding(nn.Module):
    def __init__(self, vocab_size, embedding_dim, max_seq_len, dropout=0.1):
        # vocab_size (6): মোট কয়টি শব্দ আছে। embedding_dim (6): প্রতিটি শব্দকে বোঝাতে কয়টি দশমিক সংখ্যা ব্যবহার হবে । max_seq_len (10): মডেল একসাথে সর্বোচ্চ কয়টি শব্দের বাক্য পড়তে পারবে।
        super().__init__()
        self.embedding_dim = embedding_dim
        # টোকেন এম্বেডিং লেয়ার
        # এটি একটি (6 x 6) টেবিল। প্রতিটি শব্দের মূল অর্থ এখানে জমা থাকে। padding_idx=0 মানে 0 (<PAD>) এর মান সবসময় 0.0 থাকবে।
        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )
        # পজিশন এম্বেডিং লেয়ার
        # এটি একটি (10 x 6) টেবিল। বাক্যের ০ থেকে ৯ নম্বর পজিশনের প্রতিটির জন্য আলাদা ভেক্টর এখানে থাকে।
        self.position_embedding = nn.Embedding(
            num_embeddings=max_seq_len,
            embedding_dim=embedding_dim
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch_size, seq_len = x.size()
        positions = torch.arange(0, seq_len, dtype=torch.long, device=x.device) #এটি [2, 3] তৈরি করে (কারণ "আমি" 2 নম্বরে এবং "ভাত" 3 নম্বরে আছে)।

        # টোকেন এম্বেডিং স্কেলিং + পজিশন এম্বেডিং
        # শব্দের ভেক্টর বের করে তাকে (sqrt(6) = approx 2.45) দিয়ে গুণ করে একটু বড় করা হয়, যাতে পজিশন যোগ করলে মূল অর্থ হারিয়ে না যায়।
        token_embedding = self.token_embedding(x) * math.sqrt(self.embedding_dim) 
        position_embedding = self.position_embedding(positions)

        # অর্থ + অবস্থান যোগ করে এবং ১০% মান র‍্যান্ডমলি 0 করে আউটপুট দেয়।
        return self.dropout(token_embedding + position_embedding)

# মডেল ক্লাস (Embedding + Brain Layer একসাথে) | মূল মডেল ও অনুমান করার মেশিন
# এই ক্লাসটি এম্বেডিং থেকে পাওয়া তথ্য নিয়ে পরের শব্দ কী হবে তা অনুমান করে এবং ভুল মাপে।
class ModelSLM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, max_seq_len, dropout=0.1):
        super().__init__()
        self.embedding = PositionalEmbedding(vocab_size, embedding_dim, max_seq_len, dropout)
        # প্রতিটি শব্দের ৬টি ফিচার (embedding_dim=6) ইনপুট নিয়ে, ভোকাবুলারির ৬টি শব্দের (vocab_size=6) প্রতিটির জন্য একটি করে র' raw স্কোর বা Logits বের করে।
        self.brain_layer = nn.Linear(in_features=embedding_dim, out_features=vocab_size, bias=False) # bias=False আধুনিক LLM-এর স্ট্যান্ডারড #
        # Weight Tying: ইনপুট এম্বেডিং ও আউটপুট লেয়ারের ওয়েট শেয়ার করা (পারফরম্যান্স বাড়ায়)
        # ইনপুটে শব্দ চেনার টেবিল এবং আউটপুটে শব্দ অনুমান করার টেবিলকে এক করে দেওয়া হলো।
        self.brain_layer.weight = self.embedding.token_embedding.weight

    def forward(self, x, targets=None):
        # logits = self.brain_layer(x) -> ইনপুট (1, 2, 6) থেকে আউটপুট logits-এর শেপ হয় (1, 2, 6) (১টি বাক্য, ২টি শব্দ, প্রতিটির জন্য ৬টি শব্দের স্কোর)।
        x = self.embedding(x) # Shape: (batch_size, seq_len, embedding_dim)
        logits = self.brain_layer(x) # Shape: (batch_size, seq_len, vocab_size)

        loss = None
        if targets is not None:
            # CrossEntropyLoss-এর জন্য 3D logits-কে 2D তে রূপান্তর করা হয়
            B, T, C = logits.shape # B = 1 (Batch), T = 2 (Time/Seq_len), C = 6 (Classes/Vocab_size) #
            # nn.CrossEntropyLoss(ignore_index=0) => আসল উত্তরের সাথে মডেলের অনুমানের পার্থক্য মাপে (এবং 0 বা <PAD> থাকলে তা এড়িয়ে যায়)
            loss_fn = nn.CrossEntropyLoss(ignore_index=0) # <PAD> ইগনোর করবে
            # CrossEntropyLoss ভেতরে Softmax করে নেয়, তাই logits পাঠানো হয়
            # logits.view(B * T, C) -> PyTorch-এর CrossEntropyLoss 3D ডেটা (1, 2, 6) নিতে পারে না, তাই তাকে চ্যাপ্টা করে 2D (2, 6) বানানো হলো। 
            # আর targets.view(B * T) দিয়ে [[3, 5]]-কে [3, 5] বানানো হলো।
            loss = loss_fn(logits.view(B * T, C), targets.view(B * T))

        return logits, loss
    
vocab = {"<PAD>": 0, "<UNK>": 1, "আমি": 2, "ভাত": 3, "জল": 4, "খাই": 5}
vocab_size = len(vocab)
embedding_dim = 6
max_seq_len = 10

# মডেল তৈরি
model = ModelSLM(vocab_size, embedding_dim, max_seq_len)
# ইনপুট এবং টার্গেট: (batch_size=1, seq_len=2) 2D হতে হবে
inputs = torch.tensor([[2, 3]], dtype=torch.long)   # "আমি ভাত"
targets = torch.tensor([[3, 5]], dtype=torch.long)  # "ভাত খাই"

logits, loss = model(inputs, targets)
# প্রোবাবিলিটি ও প্রেডিকশন
softmax_probabilities = torch.softmax(logits, dim=-1)
print("model ar anuman ar probabilities:\n", softmax_probabilities, "\n")
print("model sob cheye beshi probability dekhache kon word ar ID te:", torch.argmax(softmax_probabilities, dim=-1))
print("\nmodel ar vul ar poriman:", loss.item())

#output -> to -> human readable#
id_to_word = {v: k for k, v in vocab.items()}
predicted_ids = torch.argmax(softmax_probabilities, dim=-1)
predicted_words = [id_to_word[idx.item()] for idx in predicted_ids[0]]
print("model ar predicted words:", predicted_words)
next_word_id = predicted_ids[0, -1].item()
print("next word:", id_to_word[next_word_id])

# ------ steps --------- #
# ১. Input	[[2, 3]] মডেলে ঢুকল	(1, 2)
# ২. Embedding	"আমি" ও "ভাত"-এর অর্থ ও পজিশন যোগ হলো	(1, 2, 6)
# ৩. Brain Layer	২টি শব্দের প্রতিটির পরের ৬টি শব্দের স্কোর বের হলো	(1, 2, 6)
# ৪. Loss হিসাব	প্রথম অনুমানের সাথে 3 ("ভাত") এবং দ্বিতীয় অনুমানের সাথে 5 ("খাই") মিলিয়ে ভুল মাপা হলো একটি দশমিক সংখ্যা (যেমন 1.85)
