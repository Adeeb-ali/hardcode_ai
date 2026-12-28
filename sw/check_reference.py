"""Step 1: greedy text of the float model must equal the sample published with stories260K."""
import torch

from fwllm import MODEL_DIR
from fwllm.checkpoint import load
from fwllm.data import BOS, tokenizer
from fwllm.torch_model import Llama


def published_sample():
    text = (MODEL_DIR / "weights" / "readme.md").read_text()
    block = text.split("```")[3]
    return block.split("-t 0.0\n", 1)[1].strip()


def main():
    cfg, w = load()
    model, sp = Llama(cfg, w), tokenizer()
    want = published_sample()
    ids = [BOS]
    with torch.no_grad():
        while len(sp.decode(ids[1:])) < len(want):
            ids.append(int(model.logits(torch.tensor([ids]))[0, -1].argmax()))
    got = sp.decode(ids[1:])
    print(got)
    ok = got.startswith(want)
    print("MATCH" if ok else "MISMATCH")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
