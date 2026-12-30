
"""Calculate and verify the Luna model parameter count."""

from luna_eng_50m.model import LunaEnglish50M, ModelConfig


EXPECTED_PARAMETERS = 46_150_144


def calculate_parameter_breakdown(
    config: ModelConfig,
) -> dict[str, int]:
    d = config.hidden_size
    v = config.vocab_size
    f = config.intermediate_size
    n = config.num_layers

    embedding = v * d
    attention = n * 4 * d * d
    feed_forward = n * 2 * d * f
    block_norms = n * 2 * d
    final_norm = d

    return {
        "token_embedding": embedding,
        "attention": attention,
        "feed_forward": feed_forward,
        "block_norms": block_norms,
        "final_norm": final_norm,
    }


def main() -> None:
    config = ModelConfig()

    breakdown = calculate_parameter_breakdown(config)

    print("Luna English 50M — Parameter Breakdown")
    print("=" * 48)

    for name, count in breakdown.items():
        print(f"{name:20s}: {count:>15,}")

    calculated = sum(breakdown.values())

    print("-" * 48)
    print(f"{'Total':20s}: {calculated:>15,}")

    model = LunaEnglish50M(config)
    actual = model.num_parameters

    print(f"{'Actual model':20s}: {actual:>15,}")

    assert calculated == EXPECTED_PARAMETERS
    assert actual == EXPECTED_PARAMETERS

    print("\nParameter count verified successfully.")


if __name__ == "__main__":
    main()
