"""Download stories260K, its tokenizer and slices of TinyStories into model/."""
import hashlib
import urllib.request

from fwllm import MODEL_DIR

MODEL_URL = "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/"
DATA_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
MODEL_FILES = {
    "readme.md": "b743d79e10d9fdd57686aaef8fbb8ac337672dc0e098f9aebe672e4faea06ba4",
    "stories260K.pt": "eec953f9d0f139e894ef8996302680e64b24813c7a98425424f5c85f7cf4abb1",
    "stories260K.bin": "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696",
    "tok512.model": "dfff07d929db979913f166ec94a6f5ecad4c70cfed8eb5c9cbe7e464455e46f5",
    "tok512.bin": "037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312",
}
DATA_FILES = {"TinyStoriesV2-GPT4-valid.txt": 4_000_000, "TinyStories-valid.txt": 4_000_000,
              "TinyStoriesV2-GPT4-train.txt": 200_000_000}


def get(url, path, nbytes=None):
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{nbytes - 1}"} if nbytes else {})
    with urllib.request.urlopen(req) as r, open(path, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)


def main():
    (MODEL_DIR / "weights").mkdir(parents=True, exist_ok=True)
    (MODEL_DIR / "data").mkdir(parents=True, exist_ok=True)
    for name, sha in MODEL_FILES.items():
        path = MODEL_DIR / "weights" / name
        if not path.exists():
            get(MODEL_URL + name, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == sha, f"{name}: checksum mismatch"
        print("ok", name)
    for name, nbytes in DATA_FILES.items():
        path = MODEL_DIR / "data" / name
        if not path.exists():
            get(DATA_URL + name, path, nbytes)
        print("ok", name)


if __name__ == "__main__":
    main()
