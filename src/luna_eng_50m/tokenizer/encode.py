
"""Luna tokenizer encode/decode interface."""

from pathlib import Path

from tokenizers import Tokenizer

from luna_eng_50m.tokenizer.special_tokens import (
    ASSISTANT_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    END_TOKEN,
    PAD_TOKEN,
    SYSTEM_TOKEN,
    UNK_TOKEN,
    USER_TOKEN,
)


class LunaTokenizer:
    """Wrapper around the Hugging Face Tokenizer."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer

        self.pad_token_id = self._get_id(PAD_TOKEN)
        self.bos_token_id = self._get_id(BOS_TOKEN)
        self.eos_token_id = self._get_id(EOS_TOKEN)
        self.unk_token_id = self._get_id(UNK_TOKEN)

        self.system_token_id = self._get_id(SYSTEM_TOKEN)
        self.user_token_id = self._get_id(USER_TOKEN)
        self.assistant_token_id = self._get_id(ASSISTANT_TOKEN)
        self.end_token_id = self._get_id(END_TOKEN)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
    ) -> "LunaTokenizer":
        tokenizer = Tokenizer.from_file(str(path))
        return cls(tokenizer)

    def _get_id(self, token: str) -> int:
        token_id = self.tokenizer.token_to_id(token)

        if token_id is None:
            raise ValueError(
                f"Required special token is missing: {token}"
            )

        return token_id

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
    ) -> list[int]:
        return self.tokenizer.encode(
            text,
            add_special_tokens=add_special_tokens,
        ).ids

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = False,
    ) -> str:
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
        )

    def encode_batch(
        self,
        texts: list[str],
    ) -> list[list[int]]:
        return [
            encoding.ids
            for encoding in self.tokenizer.encode_batch(texts)
        ]

    def token_to_id(self, token: str) -> int | None:
        return self.tokenizer.token_to_id(token)

    def id_to_token(self, token_id: int) -> str | None:
        return self.tokenizer.id_to_token(token_id)
