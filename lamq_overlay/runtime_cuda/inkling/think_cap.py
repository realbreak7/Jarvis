"""Inkling thinking-channel budget — port of `runtime_mlx.inkling.generate._ThinkCapState`.

Counts generated `<|content_thinking|>` tokens and, when the budget is reached,
signals the decoder to inject `<|end_message|><|message_model|><|content_text|>`
so generation continues on the normal content channel.
"""
from __future__ import annotations

TOK_MSG_MODEL = 200001
TOK_CONTENT_TEXT = 200004
TOK_CONTENT_THINK = 200008
TOK_END_MSG = 200010
THINK_BREAK_TOKENS = (198, 68014, 13)
FORCED_THINK_EXIT = (TOK_END_MSG, TOK_MSG_MODEL, TOK_CONTENT_TEXT)


class ThinkCapState:
    """Deterministic `<|content_thinking|>` budget tracker (MLX `_ThinkCapState` parity)."""

    __slots__ = ("cap", "soft_start", "in_thinking", "count", "capped")

    def __init__(self, max_thinking_tokens: int):
        if max_thinking_tokens < 0:
            raise ValueError(f"max_thinking_tokens must be >= 0 or None, got {max_thinking_tokens}")
        self.cap = int(max_thinking_tokens)
        grace = min(24, self.cap // 4)
        self.soft_start = self.cap - grace
        self.in_thinking = False
        self.count = 0
        self.capped = False

    def in_check_zone(self) -> bool:
        if self.capped:
            return False
        if self.cap == 0:
            return True
        return self.in_thinking and (self.count + 1 >= self.soft_start)

    def step(self, tok: int, eos: set[int]) -> bool:
        if self.capped or tok in eos:
            self.in_thinking = False
            return False
        if tok == TOK_CONTENT_THINK and not self.in_thinking:
            self.in_thinking = True
            self.count = 0
            if self.cap == 0:
                self.in_thinking = False
                self.capped = True
                return True
            return False
        if self.in_thinking:
            if tok in (TOK_END_MSG, TOK_CONTENT_TEXT):
                self.in_thinking = False
                return False
            self.count += 1
            if self.count >= self.cap or (self.count >= self.soft_start and tok in THINK_BREAK_TOKENS):
                self.in_thinking = False
                self.capped = True
                return True
        return False
