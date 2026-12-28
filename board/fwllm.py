"""PYNQ driver for the fixed-weight stories260K overlay on the KV260."""
import os
import time

from pynq import Overlay

from tokenizer import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))

CTRL = 0x00
TOKEN = 0x10
POS = 0x18
NEXT = 0x20
SCORE = 0x30


class FixedWeightLLM:
    SEQ = 512

    def __init__(self, bitfile=os.path.join(HERE, "overlay", "fwllm.bit")):
        self.overlay = Overlay(bitfile)
        self.ip = self.overlay.fwllm_core_0
        self.tok = Tokenizer(os.path.join(HERE, "tok512.bin"))

    def step(self, token, pos):
        """Run one token at one position; returns (next token, its integer score)."""
        ip = self.ip
        ip.write(TOKEN, int(token))
        ip.write(POS, int(pos))
        ip.write(CTRL, 1)
        while not ip.read(CTRL) & 0x2:
            pass
        lo, hi = ip.read(SCORE), ip.read(SCORE + 4)
        score = (hi << 32 | lo) - (1 << 64 if hi >> 31 else 0)
        return ip.read(NEXT), score

    def generate(self, prompt="", steps=256):
        """Greedy decoding. Returns the text, the token ids and the seconds per token."""
        ids = self.tok.encode(prompt) if prompt else [Tokenizer.BOS]
        times = []
        nxt = None
        for pos in range(min(steps, self.SEQ)):
            if pos >= len(ids):
                ids.append(nxt)
                if nxt == Tokenizer.BOS:
                    break
            t = time.perf_counter()
            nxt, _ = self.step(ids[pos], pos)
            times.append(time.perf_counter() - t)
        return self.tok.decode(ids), ids, times
