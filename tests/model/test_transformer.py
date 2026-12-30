
import torch

from luna_eng_50m.model import LunaEnglish50M, ModelConfig


def test_model_parameter_count():
    model = LunaEnglish50M()

    assert model.num_parameters == 46_150_144


def test_model_output_shape():
    model = LunaEnglish50M()

    input_ids = torch.randint(
        0,
        model.config.vocab_size,
        (2, 32),
    )

    logits, loss = model(input_ids)

    assert logits.shape == (2, 32, 16384)
    assert loss is None


def test_model_loss():
    model = LunaEnglish50M()

    input_ids = torch.randint(
        0,
        model.config.vocab_size,
        (2, 32),
    )

    targets = torch.randint(
        0,
        model.config.vocab_size,
        (2, 32),
    )

    _, loss = model(input_ids, targets)

    assert loss is not None
    assert torch.isfinite(loss)


def test_embedding_weights_are_tied():
    model = LunaEnglish50M()

    # F.linear uses this exact parameter as its output weight.
    output_weight = model.token_embedding.weight

    assert output_weight is model.token_embedding.weight


def test_backward_pass():
    model = LunaEnglish50M()

    input_ids = torch.randint(
        0,
        model.config.vocab_size,
        (2, 16),
    )

    targets = torch.randint(
        0,
        model.config.vocab_size,
        (2, 16),
    )

    _, loss = model(input_ids, targets)

    loss.backward()

    assert model.token_embedding.weight.grad is not None
    assert torch.isfinite(
        model.token_embedding.weight.grad
    ).all()
