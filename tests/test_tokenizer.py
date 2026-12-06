import sys
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizers import Tokenizer
from tokenizer.build import train_bpe


def main():
    corpus = [
        "Invinox is an independently trained language model.",
        "Transformers use attention to process token sequences.",
        "Language models learn to predict the next token.",
        "Cloud training stores checkpoints in object storage.",
        "Byte-level BPE can represent every input byte.",
        "Neural networks use gradient descent during training.",
        "def forward(input_ids): return model(input_ids)",
    ] * 30

    tokenizer = train_bpe(
        corpus,
        vocab_size=320,
        min_frequency=2
    )

    print("Vocabulary:", tokenizer.get_vocab_size())

    # Test 1: Encode and decode.
    text = "Invinox predicts the next token."

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(
        encoded.ids,
        skip_special_tokens=True
    )

    assert decoded.strip() == text
    print("Encoding and decoding: PASSED")

    # Test 2: BOS and EOS.
    assert encoded.ids[0] == tokenizer.token_to_id("<bos>")
    assert encoded.ids[-1] == tokenizer.token_to_id("<eos>")

    print("BOS/EOS tokens: PASSED")

    # Test 3: Chat special tokens.
    chat = tokenizer.encode(
        "<|user|>Hello<|assistant|>"
    )

    assert tokenizer.token_to_id("<|user|>") in chat.ids
    assert tokenizer.token_to_id("<|assistant|>") in chat.ids

    print("Chat special tokens: PASSED")

    # Test 4: Save and reload.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "tokenizer.json"

        tokenizer.save(str(path))
        reloaded = Tokenizer.from_file(str(path))

        assert reloaded.encode(text).ids == encoded.ids

    print("Save and reload: PASSED")
    print("\nALL TOKENIZER TESTS PASSED")


if __name__ == "__main__":
    main()
