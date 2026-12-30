
"""Train the Luna byte-level BPE tokenizer."""

from collections.abc import Iterable
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from tokenizers.trainers import BpeTrainer

from luna_eng_50m.tokenizer.special_tokens import (
    SPECIAL_TOKENS,
    UNK_TOKEN,
    VOCAB_SIZE,
)


def build_tokenizer() -> Tokenizer:
    """Create an untrained byte-level BPE tokenizer."""

    tokenizer = Tokenizer(
        models.BPE(unk_token=UNK_TOKEN)
    )

    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False,
        use_regex=True,
    )

    tokenizer.decoder = decoders.ByteLevel()

    return tokenizer


def train_tokenizer(
    texts: Iterable[str],
    output_path: str | Path,
    vocab_size: int = VOCAB_SIZE,
    min_frequency: int = 2,
    show_progress: bool = True,
) -> Tokenizer:
    """Train and save a byte-level BPE tokenizer."""

    if vocab_size < 256 + len(SPECIAL_TOKENS):
        raise ValueError(
            "Vocabulary must accommodate the byte alphabet "
            "and special tokens."
        )

    tokenizer = build_tokenizer()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=show_progress,
    )

    tokenizer.train_from_iterator(
        texts,
        trainer=trainer,
    )

    actual_vocab_size = tokenizer.get_vocab_size()

    if actual_vocab_size != vocab_size:
        raise ValueError(
            f"Expected vocabulary size {vocab_size}, "
            f"got {actual_vocab_size}. "
            "Check the training corpus."
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tokenizer.save(str(output_path))

    return tokenizer
