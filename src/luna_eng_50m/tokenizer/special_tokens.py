
"""Special token definitions for Luna English 50M."""

PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
UNK_TOKEN = "<|unk|>"

SYSTEM_TOKEN = "<|system|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
END_TOKEN = "<|end|>"

SPECIAL_TOKENS = [
    PAD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    UNK_TOKEN,
    SYSTEM_TOKEN,
    USER_TOKEN,
    ASSISTANT_TOKEN,
    END_TOKEN,
]

SPECIAL_TOKEN_TO_NAME = {
    PAD_TOKEN: "pad",
    BOS_TOKEN: "bos",
    EOS_TOKEN: "eos",
    UNK_TOKEN: "unk",
    SYSTEM_TOKEN: "system",
    USER_TOKEN: "user",
    ASSISTANT_TOKEN: "assistant",
    END_TOKEN: "end",
}

VOCAB_SIZE = 16_384
BYTE_ALPHABET_SIZE = 256
SPECIAL_TOKEN_COUNT = len(SPECIAL_TOKENS)
