"""
Train a compact 4,096-token byte-level BPE tokenizer for the ESP32-S3 TinyLLM.

Special token IDs are fixed so the C runtime (components/tiny_llm) never needs
string lookups at inference time:
  0: <|pad|>
  1: <|bos|>
  2: <|eos|>
  3: <|facts|>
  4: <|q|>
  5: <|a|>
"""

import argparse
import json
from pathlib import Path
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|facts|>",
    "<|q|>",
    "<|a|>",
]


def iter_texts(jsonl_paths, extra_txt=None):
    for path in jsonl_paths:
        with Path(path).open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                yield row["prompt"] + row["answer"]
    if extra_txt and Path(extra_txt).exists():
        with Path(extra_txt).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield line


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a 4,096-vocab BPE tokenizer.")
    parser.add_argument("--data", nargs="+", default=["data/train.jsonl"])
    parser.add_argument("--extra_txt", type=Path, default=None, help="Optional extra English text corpus")
    parser.add_argument("--vocab_size", type=int, default=4096)
    parser.add_argument("--out", type=Path, default=Path("data/tokenizer.json"))
    args = parser.parse_args()

    tokenizer = Tokenizer(models.BPE(unk_token="<|pad|>"))
    # Metaspace with prepend_scheme="never" replaces literal spaces only, matching C tokenizer 1:1
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="never")
    tokenizer.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="never")

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
    )

    tokenizer.train_from_iterator(iter_texts(args.data, args.extra_txt), trainer=trainer)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(args.out))

    # Verify fixed special token IDs
    for expected_id, tok in enumerate(SPECIAL_TOKENS):
        actual_id = tokenizer.token_to_id(tok)
        assert actual_id == expected_id, f"Expected {tok}={expected_id}, got {actual_id}"

    print(f"Saved {tokenizer.get_vocab_size()}-token BPE tokenizer to {args.out}")
    sample = "<|facts|>\n- The ground state energy of the hydrogen atom is -13.6 eV.\n<|q|>[Level: Degree] What is the ground state energy of hydrogen?\n<|a|>The ground state energy of hydrogen is -13.6 eV."
    enc = tokenizer.encode(sample)
    print(f"Sample encoded ({len(enc.ids)} tokens): {enc.ids[:20]} ...")
    print(f"Round-trip decode: {tokenizer.decode(enc.ids, skip_special_tokens=False)}")
    for term in ("Hamiltonian", "Lagrangian", "Schrodinger", "Maxwell", "Boltzmann", "eigenvalue", "commutator", "Zeeman"):
        ids = tokenizer.encode(term).ids
        print(f"  term {term:14s} -> {len(ids)} tokens: {ids}")


if __name__ == "__main__":
    main()
