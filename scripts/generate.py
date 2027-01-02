
"""Interactive text generation for Luna English 50M."""

import argparse
from pathlib import Path

import torch
import yaml

from luna_eng_50m.model import LunaEnglish50M, ModelConfig
from luna_eng_50m.tokenizer import LunaTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_model_config(path: Path) -> ModelConfig:
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict) or not isinstance(raw.get("model"), dict):
        raise ValueError(f"Invalid model configuration: {path}")

    model_data = raw["model"]

    fields = (
        "vocab_size",
        "hidden_size",
        "num_layers",
        "num_heads",
        "intermediate_size",
        "max_seq_len",
        "rope_theta",
        "norm_eps",
        "dropout",
    )

    missing = [key for key in fields if key not in model_data]
    if missing:
        raise ValueError(f"Missing model config fields: {missing}")

    return ModelConfig(**{key: model_data[key] for key in fields})


def load_model(checkpoint_path: Path, config_path: Path, device):
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model_config = load_model_config(config_path)
    model = LunaEnglish50M(model_config)

    # Only load checkpoints you trust, since this uses pickle internally.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if "model" not in checkpoint:
        raise ValueError("Checkpoint does not contain model weights.")

    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device)
    model.eval()

    print(f"Checkpoint step: {checkpoint.get('step', 'unknown')}")
    print(f"Tokens seen: {checkpoint.get('tokens_seen', 'unknown'):,}")
    print(f"Parameters: {model.num_parameters:,}")

    return model, model_config


def filter_logits(logits, temperature, top_k, top_p):
    if temperature <= 0:
        return logits

    logits = logits / temperature

    if top_k > 0:
        k = min(top_k, logits.size(-1))
        threshold = torch.topk(logits, k).values[:, -1, None]
        logits = logits.masked_fill(logits < threshold, float("-inf"))

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(
            logits,
            descending=True,
            dim=-1,
        )

        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        sorted_remove = cumulative_probs > top_p
        sorted_remove[:, 1:] = sorted_remove[:, :-1].clone()
        sorted_remove[:, 0] = False

        remove_indices = sorted_indices[sorted_remove]
        logits[:, remove_indices] = float("-inf")

    return logits


@torch.inference_mode()
def generate(
    model,
    tokenizer,
    prompt,
    device,
    max_new_tokens=150,
    temperature=0.8,
    top_k=50,
    top_p=0.95,
):
    if not prompt.strip():
        return ""

    input_ids = tokenizer.encode(prompt)

    if not input_ids:
        raise ValueError("The prompt produced no tokens.")

    input_tensor = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=device,
    )

    stop_ids = {
        tokenizer.eos_token_id,
        tokenizer.end_token_id,
    }

    generated_ids = []

    for _ in range(max_new_tokens):
        # Keep only the most recent context tokens.
        context = input_tensor[:, -model.config.max_seq_len:]

        if device.type == "cuda":
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
            ):
                logits, _ = model(context)
        else:
            logits, _ = model(context)

        next_logits = logits[:, -1, :].float()

        if temperature <= 0:
            next_token = torch.argmax(next_logits, dim=-1)
        else:
            next_logits = filter_logits(
                next_logits,
                temperature,
                top_k,
                top_p,
            )

            probabilities = torch.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1).squeeze(-1)

        token_id = next_token.item()

        if token_id in stop_ids:
            break

        generated_ids.append(token_id)
        input_tensor = torch.cat(
            [input_tensor, next_token.unsqueeze(0)],
            dim=1,
        )

    return tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Generate text using Luna English 50M."
    )

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/pretraining/latest.pt",
    )
    parser.add_argument(
        "--model-config",
        default="configs/model.yaml",
    )
    parser.add_argument(
        "--tokenizer",
        default="artifacts/tokenizer/tokenizer.json",
    )
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive.")
    if args.temperature < 0:
        parser.error("--temperature cannot be negative.")
    if args.top_k < 0:
        parser.error("--top-k cannot be negative.")
    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0, 1].")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    checkpoint_path = PROJECT_ROOT / args.checkpoint
    config_path = PROJECT_ROOT / args.model_config
    tokenizer_path = PROJECT_ROOT / args.tokenizer

    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")

    print(f"Device: {device}")

    tokenizer = LunaTokenizer.from_file(tokenizer_path)
    model, model_config = load_model(
        checkpoint_path,
        config_path,
        device,
    )

    if tokenizer.vocab_size != model_config.vocab_size:
        raise ValueError(
            f"Tokenizer vocab ({tokenizer.vocab_size}) does not match "
            f"model vocab ({model_config.vocab_size})."
        )

    print("Luna English 50M is ready.")
    print("Type /exit to quit, /help for examples.")
    print("-" * 60)

    def run_prompt(prompt):
        output = generate(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )

        print("\nLuna:")
        print(prompt + output)
        print("-" * 60)

    if args.prompt is not None:
        run_prompt(args.prompt)
        return

    while True:
        try:
            prompt = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if prompt.lower() in {"/exit", "/quit"}:
            print("Goodbye!")
            break

        if prompt.lower() == "/help":
            print(
                "\nExample prompts:\n"
                "  The capital of France is\n"
                "  Photosynthesis is the process by which plants\n"
                "  In Python, a function is defined using the\n"
                "  Once upon a time, in a small village\n"
            )
            continue

        if not prompt:
            continue

        run_prompt(prompt)


if __name__ == "__main__":
    main()
# python scripts/generate.py \
#   --prompt "Photosynthesis is the process by which plants" \
#   --max-new-tokens 120
# python scripts/generate.py --temperature 0.6 --top-k 30 --top-p 0.9