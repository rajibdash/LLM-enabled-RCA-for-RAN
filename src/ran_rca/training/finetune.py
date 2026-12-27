# Author: Rajib Dash
"""Train a language model on labeled cases, as in the paper's Section 5.1.

LoRA adds small trainable matrices to the last Transformer blocks and leaves
the model itself unchanged. The defaults are the paper's settings; the LoRA
rank, its scale and the clipping value are not stated there and are this
project's choice. Needs ``pip install ".[train]"``.
"""
from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from ran_rca.training.variants import Example

#: Positions with this label do not count in the loss.
_IGNORED = -100


@dataclass
class TrainingSettings:
    """How to train."""

    epochs: int = 12
    learning_rate: float = 1e-5
    batch_size: int = 2
    max_tokens: int = 2048
    trained_blocks: int = 4
    lora_rank: int = 16
    lora_scale: int = 32
    clipping: float = 1.0
    seed: int = 0


def add_lora(model: Any, settings: TrainingSettings) -> Any:
    """Return the model with trainable matrices in its last blocks."""
    from peft import LoraConfig, get_peft_model

    blocks = model.config.num_hidden_layers
    config = LoraConfig(
        r=settings.lora_rank,
        lora_alpha=settings.lora_scale,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        layers_to_transform=list(range(max(0, blocks - settings.trained_blocks), blocks)),
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, config)


def encode_question(tokenizer: Any, question: str) -> list[int]:
    """Return the tokens of a question, up to where the answer starts."""
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": question}]
        return list(tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=False))
    return list(tokenizer.encode(question + "\n\nAnswer:\n"))


def encode_example(tokenizer: Any, example: Example, max_tokens: int) -> tuple[list[int], list[int]]:
    """Return the tokens and the labels of one example.

    Only the answer is learned. A question that is too long loses its
    beginning, because the answer must stay complete.
    """
    question = encode_question(tokenizer, example.question)
    answer = [*tokenizer.encode(example.answer, add_special_tokens=False), tokenizer.eos_token_id]
    question = question[-max(1, max_tokens - len(answer)):]
    return question + answer, [_IGNORED] * len(question) + answer


def train(
    model: Any,
    tokenizer: Any,
    examples: Sequence[Example],
    settings: TrainingSettings | None = None,
    after_epoch: Callable[[int, float], None] | None = None,
) -> Any:
    """Train ``model`` and return it with its LoRA matrices.

    ``after_epoch`` receives the number of the epoch and its average loss.
    """
    settings = settings or TrainingSettings()
    if not examples:
        raise ValueError("no training examples")
    torch.manual_seed(settings.seed)
    rng = random.Random(settings.seed)
    model = add_lora(model, settings)
    encoded = [encode_example(tokenizer, example, settings.max_tokens) for example in examples]
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=settings.learning_rate)
    device = next(model.parameters()).device

    model.train()
    for epoch in range(1, settings.epochs + 1):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        losses = []
        for start in range(0, len(order), settings.batch_size):
            batch = [encoded[i] for i in order[start : start + settings.batch_size]]
            longest = max(len(tokens) for tokens, _ in batch)
            tokens = torch.full((len(batch), longest), tokenizer.eos_token_id)
            labels = torch.full((len(batch), longest), _IGNORED)
            mask = torch.zeros((len(batch), longest), dtype=torch.long)
            for row, (item, target) in enumerate(batch):
                tokens[row, : len(item)] = torch.tensor(item)
                labels[row, : len(item)] = torch.tensor(target)
                mask[row, : len(item)] = 1
            loss = model(
                input_ids=tokens.to(device), attention_mask=mask.to(device), labels=labels.to(device)
            ).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, settings.clipping)
            optimizer.step()
            optimizer.zero_grad()
            losses.append(loss.item())
        if after_epoch:
            after_epoch(epoch, sum(losses) / len(losses))
    return model


@torch.no_grad()
def answer(model: Any, tokenizer: Any, question: str, max_tokens: int = 2048, new_tokens: int = 160) -> str:
    """Return the model's most likely answer to a question."""
    model.eval()
    tokens = encode_question(tokenizer, question)[-max_tokens:]
    inputs = torch.tensor([tokens], device=next(model.parameters()).device)
    output = model.generate(
        input_ids=inputs,
        attention_mask=torch.ones_like(inputs),
        max_new_tokens=new_tokens,
        do_sample=False,
        # The model may bring its own sampling values, which do not apply here.
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tokenizer.eos_token_id,
    )
    return str(tokenizer.decode(output[0][len(tokens):], skip_special_tokens=True))
