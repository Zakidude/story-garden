"""Bounded TinyStories loading, BPE tokenization, and next-token examples."""

from itertools import islice
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch.utils.data import Dataset

SPECIAL = ["[PAD]", "[BOS]", "[EOS]", "[UNK]"]


def load_stories(split: str, limit: int, seed: int = 42) -> list[str]:
    """Stream only `limit` rows from the official, independent dataset split."""
    if split not in ("train", "validation") or limit < 1:
        raise ValueError("split must be train/validation and limit must be positive")
    rows = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    if split == "train":
        rows = rows.shuffle(seed=seed, buffer_size=min(10_000, max(1_000, limit)))
    return [row["text"].strip() for row in islice(rows, limit) if row["text"].strip()]


def train_tokenizer(stories: list[str], vocab_size: int = 10_000) -> Tokenizer:
    """Learn byte-level BPE on training text only. Byte fallback avoids unknown characters."""
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tokenizer.train_from_iterator(stories, trainer=trainer, length=len(stories))
    return tokenizer


def save_tokenizer(tokenizer: Tokenizer, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(path))


def encode_story(tokenizer: Tokenizer, text: str) -> list[int]:
    return [tokenizer.token_to_id("[BOS]")] + tokenizer.encode(text).ids + [tokenizer.token_to_id("[EOS]")]


class StoryDataset(Dataset):
    """Each item is one story chunk; targets are inputs shifted one token right.

    The final real target is EOS. Padding targets use -100, ignored by cross entropy.
    A one-token overlap between chunks preserves every next-token target.
    """

    def __init__(self, stories: list[str], tokenizer: Tokenizer, context: int):
        if context < 2:
            raise ValueError("context must be at least 2")
        pad = tokenizer.token_to_id("[PAD]")
        xs, ys = [], []
        for story in stories:
            ids = encode_story(tokenizer, story)
            for start in range(0, len(ids) - 1, context):
                piece = ids[start:start + context + 1]
                x = piece[:-1] + [pad] * (context - len(piece) + 1)
                y = piece[1:] + [-100] * (context - len(piece) + 1)
                xs.append(x)
                ys.append(y)
        if not xs:
            raise ValueError("no usable stories")
        self.x = torch.from_numpy(np.asarray(xs, dtype=np.int64))
        self.y = torch.from_numpy(np.asarray(ys, dtype=np.int64))

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index]


def dataset_stats(stories: list[str], tokenizer: Tokenizer) -> dict:
    lengths = [len(tokenizer.encode(s).ids) for s in stories]
    return {"stories": len(stories), "mean_tokens": round(float(np.mean(lengths)), 1),
            "median_tokens": int(np.median(lengths)), "max_tokens": max(lengths)}
