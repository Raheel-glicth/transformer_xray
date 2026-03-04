import re
from dataclasses import dataclass


@dataclass
class TokenizationResult:
    text: str
    tokens: list[str]
    token_ids: list[int]


class SimpleTokenizer:
    """Tiny deterministic tokenizer for educational visualization."""

    def __init__(self) -> None:
        base_vocab = [
            "<pad>",
            "<bos>",
            "<eos>",
            "<unk>",
            ".",
            ",",
            "!",
            "?",
            "the",
            "a",
            "an",
            "transformer",
            "attention",
            "model",
            "x",
            "ray",
            "learns",
            "patterns",
            "token",
            "next",
            "is",
            "are",
            "awesome",
            "very",
            "small",
            "big",
            "to",
            "from",
            "and",
            "with",
            "i",
            "you",
            "we",
            "they",
            "this",
            "that",
            "visualize",
            "internal",
            "states",
            "hello",
            "world",
        ]
        self.token_to_id = {tok: idx for idx, tok in enumerate(base_vocab)}
        self.id_to_token = {idx: tok for tok, idx in self.token_to_id.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def _split(self, text: str) -> list[str]:
        lowered = text.lower().strip()
        return re.findall(r"[a-zA-Z']+|[.,!?]", lowered)

    def encode(self, text: str, add_special_tokens: bool = True) -> TokenizationResult:
        raw_tokens = self._split(text)
        tokens = raw_tokens[:]
        if add_special_tokens:
            tokens = ["<bos>"] + tokens + ["<eos>"]

        token_ids = [self.token_to_id.get(tok, self.token_to_id["<unk>"]) for tok in tokens]
        return TokenizationResult(text=text, tokens=tokens, token_ids=token_ids)

    def decode_ids(self, token_ids: list[int]) -> list[str]:
        return [self.id_to_token.get(idx, "<unk>") for idx in token_ids]
