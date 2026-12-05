import torch
import torch.nn as nn

vocab = {"<PAD>": 0, "<UNK>": 1, "আমি": 2, "ভাত": 3, "জল": 4, "খাই": 5}
vocab_size = len(vocab) # মোট ৬টি টোকেন
max_seq_len = 10
embedding_dim = 6

embedding = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=embedding_dim,
    padding_idx=0
)
brain_layer = nn.Linear(in_features=embedding_dim, out_features=vocab_size, bias=False) #bias=False দিলে weight tieing নিখুঁতভাবে কাজ করে#

inputs = torch.tensor([2, 3], dtype=torch.long)  # "আমি ভাত"
targets = torch.tensor([3, 5], dtype=torch.long)  # "ভাত খাই"

x = embedding(inputs)
logits = brain_layer(x) #kacha scores (shape:)#

# softmax diye 100% ar modhe kacha scores/shapes take niye alam #
softmax_probabilities = torch.softmax(logits, dim=-1)

print("model ar anuman ar probabilities:\n", softmax_probabilities, "\n")
print("model sob cheye beshi probability dekhache kon word ar ID te:", torch.argmax(softmax_probabilities, dim=-1))

#nn.CrossEntropyLoss(ignore_index=0) ব্যবহার করলে ভবিষ্যতে <PAD> টোকেনের ওপর মডেল অযথা ভুল ধরে সময় নষ্ট করবে না।
loss_fn = nn.CrossEntropyLoss(ignore_index=0)
loss = loss_fn(logits, targets)

print("\nmodel ar vul ar poriman:", loss.item())

# output #
# model ar anuman ar probabilities:
#  tensor([[0.2028, 0.0517, 0.1691, 0.2523, 0.1534, 0.1707],
#         [0.3653, 0.1044, 0.0912, 0.1951, 0.1317, 0.1122]],
#  ) 
# model sob cheye beshi probability dekhache kon word ar ID te: tensor([3, 0])
# model ar vul ar poriman: 1.782296895980835  মডেলটি নিজের ভুলের পরিমাণ (1.7823) মাপতে শিখে গেছে!

# প্রথম শব্দ "আমি"-এর পর সে ঠিকই 3 ("ভাত") অনুমান করেছে (সম্ভাবনা 0.2523 বা ২৫.২৩%)।
# কিন্তু দ্বিতীয় শব্দ "ভাত"-এর পর সে 5 ("খাই") না বলে ভুল করে 0 ("<PAD>") অনুমান করেছে (সম্ভাবনা 0.3653 বা ৩৬.৫৩%)।  

# ভুলের পরিমাণ (loss.item() = 1.7823):
# CrossEntropyLoss আসল উত্তর (targets = ) কতটা সম্ভাবনা পেয়েছে তার ওপর ভিত্তি করে লস হিসাব করে।
# ১ম সারিতে সঠিক উত্তর "ভাত" (index 3)-এর সম্ভাবনা = 0.2523 -> ln(0.2523) approx 1.377
# ২য় সারিতে সঠিক উত্তর "খাই" (index 5)-এর সম্ভাবনা = 0.1122 -> -ln(0.1122) approx 2.187
# এই দুটোর গড় করলে হয়: (1.377 + 2.187)/2 = 1.782! (যা আউটপুটে হুবহু এসেছে!)                                      

# NOTE: nn.CrossEntropyLoss() ভেতরে নিজে থেকেই Softmax করে নেয়, তাই loss_fn-এ সবসময় কাঁচা logits পাঠাতে হয় #



# -------------- error ------------ #
# def forward(self, x):
#         batch_size, seq_len = x.size() ata akta 2D Tensor | যা 2D ইনপুট (batch_size, seq_len) আশা করে।

# inputs = torch.tensor([2, 3], dtype=torch.long)  যা 1D টেনসর। 
# এতে কোড রান করলে ValueError: not enough values to unpack এরর আসবে! তাই ইনপুট সবসময় torch.tensor([[]]) (2D) হতে হবে।

# SLM-এ (যেমন GPT-2, Gemma, Qwen) ইনপুটের token_embedding.weight এবং আউটপুটের brain_layer.weight একই মেমোরিতে শেয়ার করা হয়। 
# এতে মডেলের প্যারামিটার অনেক কমে যায় এবং ট্রেনিং দ্রুত ও নিখুঁত হয়।

# শেষের nn.Linear লেয়ারে bias=False রাখলে Weight Tying নিখুঁতভাবে কাজ করে এবং অপ্রয়োজনীয় হিসাব কমে। #
