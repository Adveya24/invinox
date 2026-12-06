import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizer.build import train_bpe, SPECIAL_TOKENS


def read_corpus(paths):
    for path in paths:
        file_path = Path(path)

        if not file_path.is_file():
            raise FileNotFoundError(file_path)

        with file_path.open(
            "r", encoding="utf-8", errors="replace"
        ) as file:
            for line in file:
                text = line.rstrip("\r\n")
                if text.strip():
                    yield text


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="One or more text files"
    )

    parser.add_argument(
        "--output",
        default="artifacts/tokenizer"
    )

    parser.add_argument(
        "--vocab-size",
        type=int,
        default=50000
    )

    parser.add_argument(
        "--min-frequency",
        type=int,
        default=2
    )

    args = parser.parse_args()

    if args.vocab_size < len(SPECIAL_TOKENS) + 256:
        raise ValueError("Vocabulary too small for byte-level BPE")

    tokenizer = train_bpe(
        read_corpus(args.input),
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency
    )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    tokenizer.save(str(output / "tokenizer.json"))

    metadata = {
        "name": "Invinox Tokenizer",
        "algorithm": "Byte-Level BPE",
        "target_vocab_size": args.vocab_size,
        "actual_vocab_size": tokenizer.get_vocab_size(),
        "special_tokens": SPECIAL_TOKENS,
    }

    with (output / "tokenizer_config.json").open("w") as f:
        json.dump(metadata, f, indent=2)

    print("\nIN VINOX TOKENIZER TRAINED")
    print("Vocabulary:", tokenizer.get_vocab_size())
    print("Saved to:", output)


if __name__ == "__main__":
    main()
