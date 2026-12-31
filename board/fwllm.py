"""Driver for the fixed-weight stories260K core on the KV260 (load it first with install.sh)."""
import glob
import mmap
import os
import random
import struct
import time

from tokenizer import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))

BASE = 0xA0000000
SPAN = 0x10000
CTRL = 0x00
TOKEN = 0x10
POS = 0x18
NEXT = 0x20
SCORE = 0x30
TEMP = 0x48
CUTOFF = 0x50
SEED = 0x58
F_T, F_A = 8, 12


def find_device():
    """The core's UIO device if the overlay exposes one, otherwise /dev/mem (root only)."""
    for d in glob.glob("/sys/class/uio/uio*"):
        if open(os.path.join(d, "name")).read().strip() == "fwllm":
            return "/dev/" + os.path.basename(d), 0
    return "/dev/mem", BASE


class FixedWeightLLM:
    SEQ = 512

    def __init__(self):
        path, offset = find_device()
        fd = os.open(path, os.O_RDWR | os.O_SYNC)
        try:
            self.regs = mmap.mmap(fd, SPAN, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=offset)
        finally:
            os.close(fd)
        self.words = memoryview(self.regs).cast("I")
        self.tok = Tokenizer(os.path.join(HERE, "tok512.bin"))

    def step(self, token, pos, temp=0, cutoff=0, seed=0):
        """Run one token at one position with raw register values; returns (next token, its integer score)."""
        w = self.words
        w[TOKEN >> 2] = int(token)
        w[POS >> 2] = int(pos)
        w[TEMP >> 2] = int(temp)
        w[CUTOFF >> 2] = int(cutoff)
        w[SEED >> 2] = int(seed)
        w[CTRL >> 2] = 1
        while not w[CTRL >> 2] & 0x2:
            pass
        score = struct.unpack("<q", struct.pack("<II", w[SCORE >> 2], w[(SCORE >> 2) + 1]))[0]
        return w[NEXT >> 2], score

    def generate(self, prompt="", steps=256, temperature=0.0, cutoff=3.0, seed=None):
        """Decode up to steps positions. temperature 0 is greedy; above 0 the FPGA samples among the tokens whose
        logit is within cutoff of the best. Returns the text, the token ids and the seconds per token."""
        rng = random.Random(seed)
        temp = max(0, round(temperature * (1 << F_T)))
        cut = max(0, round(cutoff * (1 << F_A)))
        ids = self.tok.encode(prompt) if prompt else [Tokenizer.BOS]
        times = []
        nxt = None
        for pos in range(min(steps, self.SEQ)):
            if pos >= len(ids):
                ids.append(nxt)
                if nxt == Tokenizer.BOS:
                    break
            t = time.perf_counter()
            nxt, _ = self.step(ids[pos], pos, temp, cut, rng.getrandbits(32))
            times.append(time.perf_counter() - t)
        return self.tok.decode(ids), ids, times
