"""TinyStories validation text, tokenised the way llama2.c does it."""
import numpy as np
import sentencepiece as spm
import torch

from . import MODEL_DIR

BOS = 1


def tokenizer():
    return spm.SentencePieceProcessor(model_file=str(MODEL_DIR / "weights" / "tok512.model"))


def encode_stories(name, max_tokens):
    """BOS-separated token stream of the first stories in a TinyStories text file."""
    sp = tokenizer()
    text = (MODEL_DIR / "data" / name).read_text(encoding="utf-8", errors="ignore")
    ids = []
    for s in text.split("<|endoftext|>")[:-1]:
        s = s.strip()
        if s:
            ids.append(BOS)
            ids.extend(sp.encode(s))
            if len(ids) >= max_tokens:
                break
    return np.array(ids[:max_tokens], dtype=np.int64)


def validation_batches(name="TinyStoriesV2-GPT4-valid.txt", seq_len=512, n_seqs=256, batch=32):
    """Stories are stripped, prefixed with BOS, joined, then cut into seq_len + 1 chunks."""
    t = torch.from_numpy(encode_stories(name, n_seqs * (seq_len + 1)).reshape(-1, seq_len + 1))
    return [t[i:i + batch] for i in range(0, len(t), batch)]
