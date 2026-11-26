"""Run with `uv run --locked python examples/tokenizer_roundtrip.py`."""

from llm_core.tokenizer import ByteBPETokenizer

tokenizer = ByteBPETokenizer.train(["The robot reads a map. The robot writes a note."], 300)
text = "The robot читает карту.\x00"
ids = tokenizer.encode(text, add_eod=True)
assert tokenizer.decode_bytes(ids) == text.encode("utf-8")
print({"actual_vocab_size": tokenizer.vocab_size, "ids": ids})
print(tokenizer.decode_text(ids))
