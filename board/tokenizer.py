"""llama2.c tokenizer (tok512.bin) without dependencies, for the board."""
import struct


class Tokenizer:
    BOS, EOS = 1, 2

    def __init__(self, path):
        with open(path, "rb") as f:
            (self.max_len,) = struct.unpack("i", f.read(4))
            self.vocab, self.scores = [], []
            while True:
                head = f.read(8)
                if len(head) < 8:
                    break
                score, n = struct.unpack("fi", head)
                self.vocab.append(f.read(n))
                self.scores.append(score)
        self.index = {piece: i for i, piece in enumerate(self.vocab)}

    def encode(self, text, bos=True):
        ids = [self.index[b" "]] if text and b" " in self.index else []
        for ch in text:
            b = ch.encode("utf-8")
            if b in self.index:
                ids.append(self.index[b])
            else:
                ids.extend(byte + 3 for byte in b)
        while True:
            best, best_i = None, -1
            for i in range(len(ids) - 1):
                j = self.index.get(self.vocab[ids[i]] + self.vocab[ids[i + 1]])
                if j is not None and (best is None or self.scores[j] > self.scores[best]):
                    best, best_i = j, i
            if best is None:
                break
            ids[best_i:best_i + 2] = [best]
        return ([self.BOS] if bos else []) + ids

    def decode_piece(self, prev, token):
        piece = self.vocab[token]
        if prev == self.BOS and piece.startswith(b" "):
            piece = piece[1:]
        if piece.startswith(b"<0x") and piece.endswith(b">") and len(piece) == 6:
            piece = bytes([int(piece[3:5], 16)])
        return piece

    def decode(self, ids):
        out = b"".join(self.decode_piece(p, t) for p, t in zip(ids, ids[1:]) if t != self.BOS)
        return out.decode("utf-8", errors="replace")
