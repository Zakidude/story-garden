"""Training, validation, checkpointing, and autoregressive story sampling."""

import csv
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .model import ModelConfig, StoryGPT


@dataclass
class TrainConfig:
    steps: int = 300
    batch_size: int = 16
    learning_rate: float = 3e-4
    grad_accum: int = 2
    eval_every: int = 50
    eval_batches: int = 20
    clip_norm: float = 1.0
    seed: int = 42


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_report() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch {torch.__version__}; device: {device}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name}; total VRAM: {props.total_memory / 2**30:.2f} GiB")
    return device


def loss_for_batch(model: StoryGPT, batch, device: torch.device) -> torch.Tensor:
    x, y = (t.to(device) for t in batch)
    logits = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)


@torch.no_grad()
def validate(model: StoryGPT, loader: DataLoader, device: torch.device, max_batches: int) -> tuple[float, float]:
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for batch_index, batch in enumerate(loader):
        if batch_index >= max_batches:
            break
        x, y = (t.to(device) for t in batch)
        logits = model(x)
        # Sum over real targets; this makes the mean independent of padding.
        loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                                   ignore_index=-100, reduction="sum")
        total_loss += loss_sum.item()
        total_tokens += (y != -100).sum().item()
    if total_tokens == 0:
        raise ValueError("validation loader had no target tokens")
    mean = total_loss / total_tokens
    model.train()
    return mean, math.exp(min(mean, 80))


def checkpoint_path(run_dir: str | Path) -> Path:
    return Path(run_dir) / "latest.pt"


def save_checkpoint(run_dir, model, optimizer, step, train_config, data_config) -> None:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
             "model_config": model.config.to_dict(), "train_config": asdict(train_config),
             "data_config": data_config}
    temporary = run_dir / "latest.pt.tmp"
    torch.save(state, temporary)
    os.replace(temporary, checkpoint_path(run_dir))


def load_checkpoint(run_dir, device):
    # Only load a checkpoint you created/trust: optimizer state is pickled.
    state = torch.load(checkpoint_path(run_dir), map_location=device, weights_only=False)
    model = StoryGPT(ModelConfig(**state["model_config"]))
    model.load_state_dict(state["model"])
    return model.to(device), state


def train(model, train_data, valid_data, tokenizer, run_dir, config, data_config, device, resume=False):
    """`steps` is the final desired step, so increasing it extends a resumed run."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = run_dir / "tokenizer.json"
    if resume:
        if not tokenizer_path.exists() or not checkpoint_path(run_dir).exists():
            raise FileNotFoundError("resume needs tokenizer.json and latest.pt")
        saved = Tokenizer.from_file(str(tokenizer_path))
        if saved.to_str() != tokenizer.to_str():
            raise ValueError("tokenizer changed; rebuild data with the saved tokenizer")
    else:
        tokenizer.save(str(tokenizer_path))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=0.1)
    start = 0
    if resume:
        loaded, state = load_checkpoint(run_dir, device)
        if loaded.config.to_dict() != model.config.to_dict() or state["data_config"] != data_config:
            raise ValueError("model/data settings changed since checkpoint")
        model.load_state_dict(loaded.state_dict())
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        for group in optimizer.param_groups:
            group["lr"] = config.learning_rate
        print(f"Resuming after step {start}")
    model.to(device).train()
    train_loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True,
                              pin_memory=device.type == "cuda")
    valid_loader = DataLoader(valid_data, batch_size=config.batch_size, shuffle=False)
    train_iter = iter(train_loader)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    log_path = run_dir / "metrics.csv"
    if not resume or not log_path.exists():
        with log_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["step", "train_loss", "valid_loss", "valid_perplexity"])
    for step in range(start + 1, config.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        train_loss = 0.0
        for _ in range(config.grad_accum):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss = loss_for_batch(model, batch, device)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite training loss at step {step}")
            scaler.scale(loss / config.grad_accum).backward()
            train_loss += loss.item() / config.grad_accum
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm)
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % config.eval_every == 0 or step == config.steps:
            valid_loss, perplexity = validate(model, valid_loader, device, config.eval_batches)
            print(f"step {step}: train loss {train_loss:.3f}, validation loss {valid_loss:.3f}, perplexity {perplexity:.2f}")
            with log_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([step, train_loss, valid_loss, perplexity])
            save_checkpoint(run_dir, model, optimizer, step, config, data_config)
    return model


@torch.no_grad()
def generate(model: StoryGPT, tokenizer: Tokenizer, prompt: str, device: torch.device,
             max_new_tokens: int = 120, temperature: float = 0.8, top_k: int = 40) -> str:
    """Generate one token at a time; stop when EOS is sampled."""
    if temperature <= 0 or top_k < 1 or max_new_tokens < 1:
        raise ValueError("temperature, top_k, max_new_tokens must be positive")
    model.eval()
    bos = tokenizer.token_to_id("[BOS]")
    eos = tokenizer.token_to_id("[EOS]")
    ids = [bos] + tokenizer.encode(prompt).ids
    prompt_tokens = len(ids)
    for _ in range(max_new_tokens):
        context_ids = torch.tensor([ids[-model.config.context:]], device=device)
        logits = model(context_ids)[0, -1].float() / temperature
        # Story boundary tokens should not appear in the middle of a story.
        for token in ("[PAD]", "[BOS]", "[UNK]"):
            logits[tokenizer.token_to_id(token)] = -float("inf")
        k = min(top_k, logits.numel())
        values, indices = torch.topk(logits, k)
        probabilities = F.softmax(values, dim=-1)
        next_id = indices[torch.multinomial(probabilities, 1)].item()
        if next_id == eos:
            break
        ids.append(next_id)
    return tokenizer.decode(ids[1:prompt_tokens] + ids[prompt_tokens:], skip_special_tokens=True)
