"""
Assignment 2 - Question 2: English-to-Urdu Machine Translation
===============================================================
Implements a Transformer-based seq2seq model (Vaswani et al., 2017)
for English → Urdu translation.

Datasets (located in assignment2/data/):
  1. q2_englishurdu_dataset/
       english-corpus.txt  –  24,525 parallel lines (general/conversational)
       urdu-corpus.txt     –  24,525 parallel lines

  2. q2_biblequran_dataset/
       bible/  train.en + train.ur  (7,400 pairs)
               dev.en   + dev.ur    (300 pairs)
               test.en  + test.ur   (257 pairs)
       quran/  train.en + train.ur  (6,000 pairs)
               dev.en   + dev.ur    (214 pairs)
               test.en  + test.ur   (200 pairs)

All three sources are combined for training.
The bible/quran dev and test splits are used as the validation and test sets.

Alternatively, fine-tune Helsinki-NLP/opus-mt-en-ur (MarianMT) (see Section 7 below).
"""

import os
import math
import time
import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

# sacrebleu for BLEU evaluation
try:
    import sacrebleu
except ImportError:
    os.system("pip install sacrebleu -q")
    import sacrebleu

# sentencepiece for BPE tokenisation
try:
    import sentencepiece as spm
except ImportError:
    os.system("pip install sentencepiece -q")
    import sentencepiece as spm

# ─────────────────────────────────────────────
# 1.  CONFIGURATION
# ─────────────────────────────────────────────

class Config:
    # ── Dataset paths ──────────────────────────────────────────────────────
    # Parallel .txt files (one sentence per line, aligned by line number)
    en_txt = "data/q2_englishurdu_dataset/english-corpus.txt"
    ur_txt = "data/q2_englishurdu_dataset/urdu-corpus.txt"

    # Pre-split bible corpus
    bible_train_en = "data/q2_biblequran_dataset/bible/train.en"
    bible_train_ur = "data/q2_biblequran_dataset/bible/train.ur"
    bible_dev_en   = "data/q2_biblequran_dataset/bible/dev.en"
    bible_dev_ur   = "data/q2_biblequran_dataset/bible/dev.ur"
    bible_test_en  = "data/q2_biblequran_dataset/bible/test.en"
    bible_test_ur  = "data/q2_biblequran_dataset/bible/test.ur"

    # Pre-split quran corpus
    quran_train_en = "data/q2_biblequran_dataset/quran/train.en"
    quran_train_ur = "data/q2_biblequran_dataset/quran/train.ur"
    quran_dev_en   = "data/q2_biblequran_dataset/quran/dev.en"
    quran_dev_ur   = "data/q2_biblequran_dataset/quran/dev.ur"
    quran_test_en  = "data/q2_biblequran_dataset/quran/test.en"
    quran_test_ur  = "data/q2_biblequran_dataset/quran/test.ur"

    # BPE model and checkpoints
    spm_prefix     = "data/en_ur_bpe"
    checkpoint_dir = "checkpoints/nmt"
    log_dir        = "logs/nmt"

    # Tokenisation
    vocab_size  = 16000   # shared BPE vocabulary
    pad_id      = 0
    bos_id      = 1
    eos_id      = 2
    unk_id      = 3

    # Model hyper-parameters
    d_model      = 256
    n_heads      = 8
    n_enc_layers = 4
    n_dec_layers = 4
    d_ff         = 1024
    dropout      = 0.1
    max_seq_len  = 128

    # Training
    batch_size   = 64
    lr           = 1e-3
    warmup_steps = 4000
    n_epochs     = 10   # reduced — enough to converge within ~2 hrs
    clip_grad    = 1.0
    device       = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers  = 2
    save_every   = 5

    # Inference
    beam_size   = 4
    max_gen_len = 100


cfg = Config()

print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")


os.makedirs(cfg.checkpoint_dir, exist_ok=True)
os.makedirs(cfg.log_dir,        exist_ok=True)
os.makedirs("data",             exist_ok=True)


# ─────────────────────────────────────────────
# 2.  DATA LOADING & BPE TOKENISATION
# ─────────────────────────────────────────────

def _read_parallel_txt(en_path: str, ur_path: str) -> pd.DataFrame:
    """
    Read a pair of aligned plain-text files (one sentence per line)
    and return a cleaned DataFrame with columns 'en' and 'ur'.
    """
    with open(en_path, encoding="utf-8") as f:
        en_lines = [l.strip() for l in f]
    with open(ur_path, encoding="utf-8") as f:
        ur_lines = [l.strip() for l in f]

    assert len(en_lines) == len(ur_lines), (
        f"Line count mismatch: {en_path} ({len(en_lines)}) "
        f"vs {ur_path} ({len(ur_lines)})"
    )

    df = pd.DataFrame({"en": en_lines, "ur": ur_lines})
    # Drop empty or whitespace-only lines
    df = df[(df["en"] != "") & (df["ur"] != "")].reset_index(drop=True)
    return df


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load all three dataset sources and return (train_df, val_df, test_df).

    Strategy:
      - train : all of q2_englishurdu_dataset  +  bible/train  +  quran/train
      - val   : bible/dev  +  quran/dev
      - test  : bible/test +  quran/test

    The general English-Urdu corpus has no pre-defined split, so it goes
    entirely into training (it is conversational/general domain and large
    enough to dominate; the religious corpora provide the held-out splits).
    """
    # ── Training data ──────────────────────────────────────────────────────
    general = _read_parallel_txt(cfg.en_txt, cfg.ur_txt)
    bible_train = _read_parallel_txt(cfg.bible_train_en, cfg.bible_train_ur)
    quran_train = _read_parallel_txt(cfg.quran_train_en, cfg.quran_train_ur)

    train_df = pd.concat([general, bible_train, quran_train],
                         ignore_index=True)
    train_df = train_df.sample(frac=1, random_state=42).reset_index(drop=True)

    # ── Validation data ────────────────────────────────────────────────────
    bible_dev = _read_parallel_txt(cfg.bible_dev_en, cfg.bible_dev_ur)
    quran_dev = _read_parallel_txt(cfg.quran_dev_en, cfg.quran_dev_ur)
    val_df = pd.concat([bible_dev, quran_dev], ignore_index=True)

    # ── Test data ──────────────────────────────────────────────────────────
    bible_test = _read_parallel_txt(cfg.bible_test_en, cfg.bible_test_ur)
    quran_test = _read_parallel_txt(cfg.quran_test_en, cfg.quran_test_ur)
    test_df = pd.concat([bible_test, quran_test], ignore_index=True)

    print(f"Dataset sizes  →  train: {len(train_df):,}  "
          f"val: {len(val_df):,}  test: {len(test_df):,}")
    return train_df, val_df, test_df


def train_bpe(train_df: pd.DataFrame, prefix: str, vocab_size: int):
    """Train a shared SentencePiece BPE model on both languages."""
    tmp = "data/bpe_train_corpus.txt"
    with open(tmp, "w", encoding="utf-8") as f:
        for _, row in train_df.iterrows():
            f.write(row["en"] + "\n")
            f.write(row["ur"] + "\n")

    spm.SentencePieceTrainer.train(
        input=tmp,
        model_prefix=prefix,
        vocab_size=vocab_size,
        character_coverage=0.9995,
        model_type="bpe",
        pad_id=0, bos_id=1, eos_id=2, unk_id=3,
        pad_piece="<pad>", bos_piece="<s>", eos_piece="</s>",
    )
    print(f"BPE model saved to {prefix}.model")


# ─────────────────────────────────────────────
# 2b. DATA AUGMENTATION
# ─────────────────────────────────────────────

def augment_with_token_dropout(df: pd.DataFrame,
                                dropout_prob: float = 0.1,
                                seed: int = 42) -> pd.DataFrame:
    """
    Token-dropout augmentation: randomly delete tokens from the source
    sentence with probability `dropout_prob`.

    This forces the model to be robust to missing words and acts as a
    form of noise-based regularisation (similar to word dropout in
    Sennrich et al., 2016).

    Returns a new DataFrame with augmented pairs appended to the original.
    """
    rng = np.random.default_rng(seed)

    aug_en, aug_ur = [], []
    for _, row in df.iterrows():
        tokens = row["en"].split()
        # Keep each token with probability (1 - dropout_prob)
        kept = [t for t in tokens if rng.random() > dropout_prob]
        if len(kept) == 0:
            kept = tokens   # safety: never produce an empty sentence
        aug_en.append(" ".join(kept))
        aug_ur.append(row["ur"])   # target is unchanged

    aug_df = pd.DataFrame({"en": aug_en, "ur": aug_ur})
    combined = pd.concat([df, aug_df], ignore_index=True)
    return combined.sample(frac=1, random_state=seed).reset_index(drop=True)


def augment_with_swap(df: pd.DataFrame,
                      swap_prob: float = 0.1,
                      seed: int = 42) -> pd.DataFrame:
    """
    Random adjacent-token swap augmentation on the source side.

    For each sentence, each adjacent pair of tokens is swapped with
    probability `swap_prob`. This simulates natural word-order variation
    and improves robustness to slightly reordered inputs.

    Returns a new DataFrame with augmented pairs appended to the original.
    """
    rng = np.random.default_rng(seed)

    aug_en, aug_ur = [], []
    for _, row in df.iterrows():
        tokens = row["en"].split()
        tokens = list(tokens)   # copy
        for i in range(len(tokens) - 1):
            if rng.random() < swap_prob:
                tokens[i], tokens[i + 1] = tokens[i + 1], tokens[i]
        aug_en.append(" ".join(tokens))
        aug_ur.append(row["ur"])

    aug_df = pd.DataFrame({"en": aug_en, "ur": aug_ur})
    combined = pd.concat([df, aug_df], ignore_index=True)
    return combined.sample(frac=1, random_state=seed + 1).reset_index(drop=True)


def apply_augmentation(train_df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all augmentation strategies to the training set and return
    the enlarged DataFrame.

    Augmentation pipeline:
      1. Token dropout  (p=0.10) — robustness to missing words
      2. Adjacent token swap (p=0.10) — robustness to word-order noise

    The original sentences are always retained; augmented copies are
    appended, roughly tripling the training set size.
    """
    print(f"Training set before augmentation: {len(train_df):,} pairs")

    df_drop = augment_with_token_dropout(train_df, dropout_prob=0.10)
    df_aug  = augment_with_swap(df_drop, swap_prob=0.10)

    print(f"Training set after  augmentation: {len(df_aug):,} pairs")
    return df_aug


class TranslationDataset(Dataset):
    """Tokenises sentence pairs on-the-fly using a SentencePiece model."""

    def __init__(self, df: pd.DataFrame, sp_model: spm.SentencePieceProcessor,
                 max_len: int = 128):
        self.df      = df
        self.sp      = sp_model
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def encode(self, text: str) -> list:
        ids = [cfg.bos_id] + self.sp.encode(text) + [cfg.eos_id]
        return ids[:self.max_len]

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        src = torch.tensor(self.encode(row["en"]), dtype=torch.long)
        tgt = torch.tensor(self.encode(row["ur"]), dtype=torch.long)
        return src, tgt


def collate_fn(batch):
    """Pad sequences in a batch to the same length."""
    srcs, tgts = zip(*batch)
    src_pad = pad_sequence(srcs, batch_first=True, padding_value=cfg.pad_id)
    tgt_pad = pad_sequence(tgts, batch_first=True, padding_value=cfg.pad_id)
    return src_pad, tgt_pad


# ─────────────────────────────────────────────
# 3.  TRANSFORMER MODEL
# ─────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class TransformerNMT(nn.Module):
    """
    Sequence-to-sequence Transformer for machine translation.
    Uses PyTorch's built-in nn.Transformer as the backbone.
    """

    def __init__(self, vocab_size: int, d_model: int, n_heads: int,
                 n_enc_layers: int, n_dec_layers: int, d_ff: int,
                 dropout: float, max_seq_len: int):
        super().__init__()

        self.d_model = d_model

        # Shared embedding (both languages use the same BPE vocabulary)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=cfg.pad_id)
        self.pos_enc   = PositionalEncoding(d_model, dropout, max_seq_len + 10)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=n_heads,
            num_encoder_layers=n_enc_layers,
            num_decoder_layers=n_dec_layers,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
        )

        self.fc_out = nn.Linear(d_model, vocab_size)

        # Tie input and output embeddings (reduces parameters, improves quality)
        self.fc_out.weight = self.embedding.weight

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def make_src_key_padding_mask(self, src: torch.Tensor) -> torch.Tensor:
        """True where padding tokens are (to be ignored by attention)."""
        return src == cfg.pad_id   # (batch, src_len)

    def make_tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
        """Causal (autoregressive) mask for the decoder (boolean)."""
        tgt_len = tgt.size(1)
        # Use dtype=torch.bool so it matches the bool key_padding_masks,
        # avoiding the nested-tensor fallback and the deprecation warning.
        return nn.Transformer.generate_square_subsequent_mask(
            tgt_len, device=tgt.device, dtype=torch.bool
        )

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """
        src: (batch, src_len)
        tgt: (batch, tgt_len)  — teacher-forced during training
        Returns logits: (batch, tgt_len, vocab_size)
        """
        src_key_padding_mask = self.make_src_key_padding_mask(src)
        tgt_key_padding_mask = self.make_src_key_padding_mask(tgt)
        tgt_mask             = self.make_tgt_mask(tgt)

        src_emb = self.pos_enc(self.embedding(src) * math.sqrt(self.d_model))
        tgt_emb = self.pos_enc(self.embedding(tgt) * math.sqrt(self.d_model))

        out = self.transformer(
            src_emb, tgt_emb,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        return self.fc_out(out)   # (batch, tgt_len, vocab_size)


# ─────────────────────────────────────────────
# 4.  LEARNING-RATE SCHEDULE (Noam / Warmup)
# ─────────────────────────────────────────────

class NoamScheduler:
    """
    Implements the learning-rate schedule from "Attention is All You Need":
      lr = d_model^{-0.5} * min(step^{-0.5}, step * warmup^{-1.5})
    """

    def __init__(self, optimizer, d_model: int, warmup_steps: int):
        self.optimizer    = optimizer
        self.d_model      = d_model
        self.warmup_steps = warmup_steps
        self._step        = 0

    def step(self):
        self._step += 1
        lr = (self.d_model ** -0.5) * min(
            self._step ** -0.5,
            self._step * self.warmup_steps ** -1.5
        )
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr


# ─────────────────────────────────────────────
# 5.  TRAINING
# ─────────────────────────────────────────────

def train():
    device = torch.device(cfg.device)
    print(f"Training on: {device}")

    # ── Load data ─────────────────────────────────────────────────────────
    train_df, val_df, test_df = load_splits()

    # ── BPE tokeniser ─────────────────────────────────────────────────────
    bpe_model_path = cfg.spm_prefix + ".model"
    if not os.path.exists(bpe_model_path):
        print("Training BPE model...")
        train_bpe(train_df, cfg.spm_prefix, cfg.vocab_size)

    sp = spm.SentencePieceProcessor()
    sp.load(bpe_model_path)

    # ── Data augmentation ─────────────────────────────────────────────────
    train_df = apply_augmentation(train_df)

    # ── Datasets & loaders ────────────────────────────────────────────────
    train_ds = TranslationDataset(train_df, sp, cfg.max_seq_len)
    val_ds   = TranslationDataset(val_df,   sp, cfg.max_seq_len)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size,
                              shuffle=True,  collate_fn=collate_fn,
                              num_workers=cfg.num_workers)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.batch_size,
                              shuffle=False, collate_fn=collate_fn,
                              num_workers=cfg.num_workers)

    # ── Model ─────────────────────────────────────────────────────────────
    model = TransformerNMT(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_enc_layers=cfg.n_enc_layers,
        n_dec_layers=cfg.n_dec_layers,
        d_ff=cfg.d_ff,
        dropout=cfg.dropout,
        max_seq_len=cfg.max_seq_len,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    # ── Loss & optimiser ──────────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss(ignore_index=cfg.pad_id, label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = NoamScheduler(optimizer, cfg.d_model, cfg.warmup_steps)

    # ── Resume ────────────────────────────────────────────────────────────
    start_epoch = 1
    ckpt_path   = os.path.join(cfg.checkpoint_dir, "latest.pth")
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler._step = ckpt.get("sched_step", 0)
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from epoch {ckpt['epoch']}")

    # ── Training loop ─────────────────────────────────────────────────────
    history = {"train_loss": [], "val_loss": [], "bleu": []}

    for epoch in range(start_epoch, cfg.n_epochs + 1):
        model.train()
        total_loss = 0.0
        t0 = time.time()

        for src, tgt in train_loader:
            src, tgt = src.to(device), tgt.to(device)

            # Teacher forcing: feed tgt[:-1] as input, predict tgt[1:]
            tgt_in  = tgt[:, :-1]
            tgt_out = tgt[:, 1:]

            logits = model(src, tgt_in)   # (batch, tgt_len-1, vocab)
            loss   = criterion(logits.reshape(-1, cfg.vocab_size),
                               tgt_out.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
            scheduler.step()
            optimizer.step()

            total_loss += loss.item()

        avg_train = total_loss / len(train_loader)

        # ── Validation ────────────────────────────────────────────────────
        val_loss = evaluate(model, val_loader, criterion, device)
        # BLEU is expensive (greedy decode per sentence) — only run every 5 epochs
        if epoch % 5 == 0 or epoch == cfg.n_epochs:
            bleu = compute_bleu(model, val_df.head(50), sp, device)
        else:
            bleu = -1.0   # skip

        elapsed = time.time() - t0
        print(f"Epoch {epoch:3d}/{cfg.n_epochs}  "
              f"train_loss={avg_train:.4f}  val_loss={val_loss:.4f}  "
              f"BLEU={bleu:.2f}  ({elapsed:.1f}s)")

        history["train_loss"].append(avg_train)
        history["val_loss"].append(val_loss)
        history["bleu"].append(bleu)

        # ── Save checkpoint ───────────────────────────────────────────────
        if epoch % cfg.save_every == 0 or epoch == cfg.n_epochs:
            ckpt = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "sched_step": scheduler._step,
            }
            torch.save(ckpt, os.path.join(cfg.checkpoint_dir, f"epoch_{epoch:03d}.pth"))
            torch.save(ckpt, ckpt_path)
            print(f"  ✓ Checkpoint saved at epoch {epoch}")

    # ── Final test evaluation ──────────────────────────────────────────────
    test_ds     = TranslationDataset(test_df, sp, cfg.max_seq_len)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size,
                             shuffle=False, collate_fn=collate_fn,
                             num_workers=cfg.num_workers)
    test_loss = evaluate(model, test_loader, criterion, device)
    test_bleu = compute_bleu(model, test_df.head(50), sp, device)
    print(f"\nTest  →  loss={test_loss:.4f}  BLEU={test_bleu:.2f}")

    return model, sp, history


# ─────────────────────────────────────────────
# 6.  EVALUATION
# ─────────────────────────────────────────────

def evaluate(model, loader, criterion, device):
    """Compute average cross-entropy loss on a data loader."""
    model.eval()
    total = 0.0
    with torch.no_grad():
        for src, tgt in loader:
            src, tgt = src.to(device), tgt.to(device)
            tgt_in  = tgt[:, :-1]
            tgt_out = tgt[:, 1:]
            logits  = model(src, tgt_in)
            loss    = criterion(logits.reshape(-1, cfg.vocab_size),
                                tgt_out.reshape(-1))
            total  += loss.item()
    return total / len(loader)


def greedy_decode(model, src: torch.Tensor, sp, device,
                  max_len: int = 100) -> str:
    """
    Greedy decoding: at each step pick the token with the highest probability.
    """
    model.eval()
    src = src.unsqueeze(0).to(device)   # (1, src_len)

    with torch.no_grad():
        # Encode source
        src_emb = model.pos_enc(
            model.embedding(src) * math.sqrt(model.d_model)
        )
        src_pad_mask = model.make_src_key_padding_mask(src)
        memory = model.transformer.encoder(src_emb,
                                           src_key_padding_mask=src_pad_mask)

        # Decode token by token
        tgt_ids = [cfg.bos_id]
        for _ in range(max_len):
            tgt = torch.tensor([tgt_ids], dtype=torch.long, device=device)
            tgt_emb  = model.pos_enc(
                model.embedding(tgt) * math.sqrt(model.d_model)
            )
            tgt_mask = model.make_tgt_mask(tgt)
            out = model.transformer.decoder(
                tgt_emb, memory,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=src_pad_mask,
            )
            logits  = model.fc_out(out[:, -1, :])   # (1, vocab)
            next_id = logits.argmax(-1).item()
            if next_id == cfg.eos_id:
                break
            tgt_ids.append(next_id)

    return sp.decode(tgt_ids[1:])   # strip <s>


def compute_bleu(model, df: pd.DataFrame, sp, device) -> float:
    """Compute corpus BLEU on a subset of the validation set."""
    hypotheses = []
    references = []

    for _, row in df.iterrows():
        src_ids = [cfg.bos_id] + sp.encode(row["en"]) + [cfg.eos_id]
        src_ids = src_ids[:cfg.max_seq_len]
        src     = torch.tensor(src_ids, dtype=torch.long)
        hyp     = greedy_decode(model, src, sp, device, cfg.max_gen_len)
        hypotheses.append(hyp)
        references.append(row["ur"])

    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    return bleu.score


# ─────────────────────────────────────────────
# 7.  FINE-TUNING MarianMT (Helsinki-NLP/opus-mt-en-ur)
# ─────────────────────────────────────────────

def finetune_marian(n_epochs: int = 3, batch_size: int = 32):
    """
    Fine-tune Helsinki-NLP/opus-mt-en-ur (MarianMT) on the English-Urdu corpus.
    ~300MB model, fits easily on 12GB VRAM, trains in ~20-30 min.
    Requires: pip install transformers datasets
    """
    try:
        from transformers import (MarianMTModel, MarianTokenizer,
                                  Seq2SeqTrainer, Seq2SeqTrainingArguments,
                                  DataCollatorForSeq2Seq)
        from datasets import Dataset as HFDataset
    except ImportError:
        print("Install transformers and datasets: pip install transformers datasets")
        return

    MODEL_NAME  = "Helsinki-NLP/opus-mt-en-ur"
    marian_dir  = Path(__file__).parent / "checkpoints" / "marian" / "final"

    # Skip training if checkpoint already exists
    if marian_dir.exists():
        print(f"MarianMT checkpoint found at {marian_dir}, skipping training.")
        return

    tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
    model     = MarianMTModel.from_pretrained(MODEL_NAME)

    train_df, val_df, _ = load_splits()

    def tokenize(batch):
        model_inputs = tokenizer(
            batch["en"],
            text_target=batch["ur"],
            max_length=128,
            truncation=True,
            padding="max_length",
        )
        return model_inputs

    train_hf  = HFDataset.from_pandas(train_df[["en", "ur"]])
    val_hf    = HFDataset.from_pandas(val_df[["en", "ur"]])
    train_tok = train_hf.map(tokenize, batched=True)
    val_tok   = val_hf.map(tokenize,   batched=True)

    args = Seq2SeqTrainingArguments(
        output_dir="checkpoints/mbart",
        num_train_epochs=n_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        warmup_steps=200,
        weight_decay=0.01,
        logging_dir="logs/mbart",
        logging_steps=50,
        eval_strategy="no",          # skip eval — generation-based eval is too slow
        save_strategy="steps",
        save_steps=500,
        predict_with_generate=False,
        fp16=torch.cuda.is_available(),
        max_steps=1000,
        gradient_accumulation_steps=2,
        dataloader_num_workers=2,
    )

    collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    trainer  = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        data_collator=collator,
    )
    print(f"Trainer device: {trainer.args.device}")
    print(f"Model device:   {next(model.parameters()).device}")
    trainer.train()
    trainer.save_model("checkpoints/marian/final")
    tokenizer.save_pretrained("checkpoints/marian/final")
    print("MarianMT fine-tuning complete.")


# ─────────────────────────────────────────────
# 8.  DEMO TRANSLATIONS
# ─────────────────────────────────────────────

def demo_translations(model, sp, device, sentences: list = None):
    """Print example English → Urdu translations."""
    if sentences is None:
        sentences = [
            "Hello, how are you?",
            "The weather is very nice today.",
            "I want to learn Urdu.",
            "Artificial intelligence is changing the world.",
            "Please help me find the nearest hospital.",
        ]

    print("\n── Demo Translations ──────────────────────────────")
    for en in sentences:
        src_ids = [cfg.bos_id] + sp.encode(en) + [cfg.eos_id]
        src     = torch.tensor(src_ids[:cfg.max_seq_len], dtype=torch.long)
        ur      = greedy_decode(model, src, sp, device, cfg.max_gen_len)
        print(f"  EN: {en}")
        print(f"  UR: {ur}\n")

def demo_translations_marian(sentences=None):
    from transformers import MarianMTModel, MarianTokenizer

    # Resolve to absolute path with forward slashes (backslashes break HF's validator)
    marian_dir = Path(__file__).parent / "checkpoints" / "marian" / "final"
    marian_dir = marian_dir.as_posix()

    tokenizer = MarianTokenizer.from_pretrained(marian_dir)
    model     = MarianMTModel.from_pretrained(marian_dir)
    model.eval()

    if sentences is None:
        sentences = [
            "Hello, how are you?",
            "The weather is very nice today.",
            "I want to learn Urdu.",
            "Artificial intelligence is changing the world.",
            "Please help me find the nearest hospital.",
        ]

    print("\n── MarianMT Demo Translations ─────────────────────")
    for en in sentences:
        inputs = tokenizer(en, return_tensors="pt", padding=True)
        out = model.generate(**inputs)
        ur = tokenizer.decode(out[0], skip_special_tokens=True)
        print(f"  EN: {en}")
        print(f"  UR: {ur}\n")

# ─────────────────────────────────────────────
# 9.  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    model, sp, history = train()
    device = torch.device(cfg.device)
    demo_translations(model, sp, device)

    finetune_marian(n_epochs=3, batch_size=32)
    demo_translations_marian()
