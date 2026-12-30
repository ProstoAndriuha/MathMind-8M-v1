"""Minimal single-digit arithmetic tokenizer (~23 active tokens)."""

from __future__ import annotations

import re

SPECIAL_TOKENS: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<think>",
    "</think>",
    "<step>",
    "<ans>",
)

DIGIT_TOKENS: tuple[str, ...] = tuple(str(d) for d in range(10))
OP_TOKENS: tuple[str, ...] = ("+", "-", "*", "/", "(", ")")

# Full vocabulary: 23 tokens total.
VOCAB: tuple[str, ...] = SPECIAL_TOKENS + DIGIT_TOKENS + OP_TOKENS

_DIGIT_RE = re.compile(r"\d+")


def reverse_digits(text: str) -> str:
    """Reverse every contiguous run of digits (LSB-first for arithmetic)."""
    return _DIGIT_RE.sub(lambda m: m.group(0)[::-1], text)


def unreverse_digits(text: str) -> str:
    """Inverse of reverse_digits (it is an involution)."""
    return reverse_digits(text)


class MathTokenizer:
    """Exact character/special-token tokenizer for arithmetic expressions and CoT."""

    def __init__(self) -> None:
        self.tokens = list(VOCAB)
        self.stoi = {tok: i for i, tok in enumerate(self.tokens)}
        self.itos = {i: tok for i, tok in enumerate(self.tokens)}

        self.pad_id = self.stoi["<pad>"]
        self.bos_id = self.stoi["<bos>"]
        self.eos_id = self.stoi["<eos>"]
        self.think_id = self.stoi["<think>"]
        self.end_think_id = self.stoi["</think>"]
        self.step_id = self.stoi["<step>"]
        self.ans_id = self.stoi["<ans>"]

        self.digit_ids = frozenset(self.stoi[d] for d in DIGIT_TOKENS)
        self._special_sorted = sorted(SPECIAL_TOKENS, key=len, reverse=True)
        self._special_pattern = re.compile(
            "|".join(re.escape(s) for s in self._special_sorted)
        )

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def encode(self, text: str) -> list[int]:
        """Encode string containing special tags, digits, and arithmetic symbols."""
        ids: list[int] = []
        pos = 0
        n = len(text)
        while pos < n:
            m = self._special_pattern.match(text, pos)
            if m is not None:
                ids.append(self.stoi[m.group(0)])
                pos = m.end()
                continue
            ch = text[pos]
            if ch in (" ", "\t", "\n", "\r"):
                pos += 1
                continue
            if ch not in self.stoi:
                raise ValueError(f"Unknown character {ch!r} in text: {text!r}")
            ids.append(self.stoi[ch])
            pos += 1
        return ids

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        """Decode token IDs back to string."""
        special_set = set(SPECIAL_TOKENS)
        out: list[str] = []
        for idx in ids:
            tok = self.itos.get(int(idx))
            if tok is None:
                raise ValueError(f"Invalid token id: {idx}")
            if skip_special and tok in special_set:
                continue
            out.append(tok)
        return "".join(out)

    def is_digit_id(self, token_id: int) -> bool:
        return token_id in self.digit_ids

    def format_prompt(self, expr: str) -> str:
        """Format prompt prefix before reasoning tokens."""
        clean = expr.replace(" ", "")
        return f"<bos>{clean}<think>"

    def format_sample(
        self,
        expr: str,
        steps: list[str],
        answer: int | str,
        *,
        reverse_cot_digits: bool = False,
    ) -> str:
        """Format complete training sequence: prompt + <step> chain + <ans> + <eos>."""
        clean_expr = expr.replace(" ", "")
        ans_str = str(answer)
        if reverse_cot_digits:
            proc_steps = [reverse_digits(s.replace(" ", "")) for s in steps]
            proc_ans = reverse_digits(ans_str)
        else:
            proc_steps = [s.replace(" ", "") for s in steps]
            proc_ans = ans_str

        step_block = "".join(f"<step>{s}" for s in proc_steps)
        return f"<bos>{clean_expr}<think>{step_block}</think><ans>{proc_ans}<eos>"

    def parse_completion(
        self,
        text: str,
        *,
        reverse_cot_digits: bool = False,
    ) -> tuple[list[str] | None, str | None, bool]:
        """Parse generated text after '<bos>{expr}<think>'.

        Returns:
            (steps, answer_str, format_ok)
        """
        # Strip leading/trailing special wrappers if full sequence was passed.
        if "<think>" in text:
            text = text.split("<think>", 1)[1]
        has_eos = "<eos>" in text
        if has_eos:
            text = text.split("<eos>", 1)[0]

        if "</think>" not in text:
            return None, None, False
        think_part, rest = text.split("</think>", 1)
        if not rest.startswith("<ans>"):
            return None, None, False
        ans_part = rest[len("<ans>") :].strip()
        if not ans_part or any(tag in ans_part for tag in SPECIAL_TOKENS):
            return None, None, False

        if not think_part.startswith("<step>"):
            return None, None, False
        raw_steps = think_part.split("<step>")[1:]
        if not raw_steps or any(not s.strip() for s in raw_steps):
            return None, None, False

        steps = [s.replace(" ", "") for s in raw_steps]
        ans = ans_part.replace(" ", "")
        if reverse_cot_digits:
            steps = [unreverse_digits(s) for s in steps]
            ans = unreverse_digits(ans)

        format_ok = has_eos and all(not any(t in s for t in SPECIAL_TOKENS) for s in steps)
        return steps, ans, format_ok
