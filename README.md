# Bengali SLM

A step-by-step PyTorch implementation of a Bengali Small Language Model (SLM), from tensors to a decoder-only transformer.

## Contents

| File | Topic |
| --- | --- |
| `01-torch-tensor-data.py` | Tensors and data handling |
| `02-torch-nn.py` | `torch.nn` basics |
| `03-torch-positional.py` | Positional encoding |
| `04-torch-positional-embedding.py` | Positional embeddings |
| `05-torch-nn-linear.py` | Linear layers |
| `06-torch-softmax.py` | Softmax |
| `06.1-torch-softmax-loss.py` | Softmax and loss |
| `07-torch-adamW.py` / `07.1-torch-adamW.py` | AdamW optimizer |
| `08-torch-multiheadattention.py` | Multi-head attention |
| `08.1-torch-adamW-attention.py` | Attention with AdamW |
| `08.2-torch-adamW-multiheadattention.py` | Multi-head attention with AdamW |
| `09-torch-multiattention-ffn.py` | Multi-head attention + FFN |
| `09.1-torch-RoPE-RMSNorm-SWIGLUFFN-MHAttention+Flash-Attention.py` | RoPE, RMSNorm, SwiGLU FFN, flash attention |
| `10-torch-slm.py` | Full SLM training script |

## Getting started

```bash
pip install torch
python 10-torch-slm.py
```

## Requirements

- Python 3.10+
- PyTorch
