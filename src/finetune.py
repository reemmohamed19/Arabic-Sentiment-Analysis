"""Shared code for the AraBERT experiments.

Re-implementation of the BERT-FiT setting of
    Sun, Qiu, Xu, Huang. "How to Fine-Tune BERT for Text Classification?" (2019),
applied to Arabic hotel reviews (HARD).

Everything that the paper specifies is a default in ``PAPER_CFG`` below (with the paper section in the comment).
"""

import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoModelForMaskedLM, AutoTokenizer, get_linear_schedule_with_warmup

# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------
PAPER_CFG = dict(
    base_model='aubmindlab/bert-base-arabertv02',  # paper: BERT-base (12 blocks, 12 heads, hidden 768), Sec. 3
    text_col='bert_text',                           # light-cleaned review text (see notebook 01)
    label_col='label',
    max_len=512,                                    # paper: BERT takes at most 512 tokens, Sec. 3 / 5.3.1
    head_len=128, tail_len=382,                     # paper: head+tail truncation (first 128 + last 382), Sec. 5.3.1
    batch_size=24,                                  # paper: 24, Sec. 5.2
    epochs=4,                                       # paper: max 4 epochs, keep the best model on validation, Sec. 5.2
    lr=2e-5,                                        # paper: base learning rate 2e-5, Sec. 5.2
    layer_decay=0.95,                               # paper: xi = 0.95, Sec. 5.3.4 (Table 4)
    warmup_prop=0.1,                                # paper: warm-up proportion 0.1, Sec. 5.2
    stlr_ratio=32,                                  # ULMFiT slanted triangular LR (Howard & Ruder), ratio = 32
    dropout=0.1,                                    # paper: dropout always 0.1, Sec. 5.2
    betas=(0.9, 0.999),                             # paper: Adam beta1=0.9, beta2=0.999, Sec. 5.2
    weight_decay=0.0,                               # plain Adam as in the paper (no weight decay)
    clip=1.0,                                       # not in the paper; standard BERT gradient clipping (our addition)
    fp16=True,                                      # not in the paper; mixed precision for the free GPU (our addition)
)

LABEL_NAMES = ['Negative', 'Positive']


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def load_splits(proc_dir, text_col='bert_text', label_col='label'):
    """Read train.csv / val.csv / test.csv created by notebook 01."""
    splits = {}
    for name in ('train', 'val', 'test'):
        df = pd.read_csv(Path(proc_dir) / f'{name}.csv')
        df = df.dropna(subset=[text_col, label_col]).reset_index(drop=True)
        df[label_col] = df[label_col].astype(int)
        assert set(df[label_col].unique()) <= {0, 1}, f'{name}: labels must be 0/1'
        splits[name] = df
    return splits


def head_tail_ids(token_ids, max_len=512, head_len=128, tail_len=382):
    """Keep the first `head_len` and the last `tail_len` word pieces of a long text (paper Sec. 5.3.1).

    The budget is max_len - 2 because [CLS] and [SEP] are added afterwards.
    Texts that fit in the budget are returned unchanged.
    """
    budget = max_len - 2
    if len(token_ids) <= budget:
        return list(token_ids)
    head = min(head_len, budget)
    tail = min(tail_len, budget - head)
    return list(token_ids[:head]) + (list(token_ids[-tail:]) if tail > 0 else [])


class ReviewDataset(Dataset):
    """Pre-tokenizes all texts once (word pieces, head+tail truncation) and keeps the ids."""

    def __init__(self, texts, labels, tokenizer, cfg):
        raw_ids = tokenizer(list(map(str, texts)), add_special_tokens=False, truncation=False,
                            verbose=False)['input_ids']
        cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
        self.ids = [[cls_id] + head_tail_ids(t, cfg['max_len'], cfg['head_len'], cfg['tail_len']) + [sep_id]
                    for t in raw_ids]
        self.labels = [int(y) for y in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.ids[i], self.labels[i]


class PadCollator:
    """Dynamic padding: pad every batch to its own longest sequence."""

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        longest = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), longest), self.pad_id, dtype=torch.long)
        attention = torch.zeros((len(batch), longest), dtype=torch.long)
        for i, (ids, _) in enumerate(batch):
            input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention[i, :len(ids)] = 1
        labels = torch.tensor([y for _, y in batch], dtype=torch.long)
        return input_ids, attention, labels


def make_loader(df, tokenizer, cfg, shuffle, seed=0, batch_size=None):
    ds = ReviewDataset(df[cfg['text_col']].tolist(), df[cfg['label_col']].tolist(), tokenizer, cfg)
    gen = torch.Generator().manual_seed(seed)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    return DataLoader(ds, batch_size=batch_size or cfg['batch_size'], shuffle=shuffle, generator=gen,
                      collate_fn=PadCollator(pad_id))


# --------------------------------------------------------------------------------------
# Model: paper Eq. (1)  p(c|h) = softmax(W h),  h = final hidden state of [CLS]
# --------------------------------------------------------------------------------------
class AraBertClsClassifier(nn.Module):
    def __init__(self, base_model, num_labels=2, dropout=0.1):
        super().__init__()
        config = AutoConfig.from_pretrained(base_model, hidden_dropout_prob=dropout,
                                            attention_probs_dropout_prob=dropout)
        self.encoder = AutoModel.from_pretrained(base_model, config=config)
        self.encoder.pooler = None            # the paper uses the raw [CLS] state, not BERT's pooler
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(config.hidden_size, num_labels)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.classifier(self.dropout(hidden[:, 0]))


# --------------------------------------------------------------------------------------
# Optimizer: layer-wise decreasing learning rate (paper Sec. 4.1, Eq. 2) and slanted triangular schedule
# --------------------------------------------------------------------------------------
def layerwise_param_groups(model, base_lr, xi):
    """Top encoder block and the classifier get `base_lr`; every lower block gets xi times the one above.

    lr(block i) = base_lr * xi^(L-1-i),  lr(embeddings) = base_lr * xi^L,  with L = number of blocks.
    xi = 1.0 gives the same rate to every layer.
    """
    n_layers = model.encoder.config.num_hidden_layers
    used = set()

    def collect(prefix):
        params = [p for n, p in model.named_parameters() if n.startswith(prefix)]
        used.update(id(p) for p in params)
        return params

    groups = [{'name': 'classifier', 'params': collect('classifier'), 'lr': base_lr}]
    for i in range(n_layers - 1, -1, -1):
        groups.append({'name': f'layer_{i}', 'params': collect(f'encoder.encoder.layer.{i}.'),
                       'lr': base_lr * xi ** (n_layers - 1 - i)})
    groups.append({'name': 'embeddings', 'params': collect('encoder.embeddings'),
                   'lr': base_lr * xi ** n_layers})
    assert used == {id(p) for p in model.parameters()}, 'some parameters are not in any group'
    return groups


def stlr_factor(step, total_steps, cut_frac=0.1, ratio=32):
    """Slanted triangular learning-rate multiplier (Howard & Ruder, 2018), used by the paper.

    The rate rises linearly from lr/ratio to lr during the first `cut_frac` of the steps (the warm-up),
    then decays linearly back to lr/ratio at the last step.
    """
    cut = max(1, int(total_steps * cut_frac))
    if step < cut:
        p = step / cut
    else:
        p = 1.0 - (step - cut) / max(1, total_steps - cut)
    p = min(max(p, 0.0), 1.0)
    return (1.0 + p * (ratio - 1)) / ratio


def build_optimizer(model, cfg, total_steps, xi=None):
    xi = cfg['layer_decay'] if xi is None else xi
    groups = layerwise_param_groups(model, cfg['lr'], xi)
    optimizer = torch.optim.AdamW(groups, betas=tuple(cfg['betas']), weight_decay=cfg['weight_decay'])
    scheduler = LambdaLR(optimizer, lambda s: stlr_factor(s, total_steps, cfg['warmup_prop'], cfg['stlr_ratio']))
    return optimizer, scheduler


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------
def compute_metrics(labels, preds):
    labels, preds = np.asarray(labels), np.asarray(preds)
    acc = accuracy_score(labels, preds)
    p, r, f1, support = precision_recall_fscore_support(labels, preds, labels=[0, 1], average=None, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(labels, preds, labels=[0, 1], average='macro', zero_division=0)
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    return {
        'accuracy': float(acc), 'error_rate_pct': float(100.0 * (1.0 - acc)),
        'macro_precision': float(mp), 'macro_recall': float(mr), 'macro_f1': float(mf),
        'precision_per_class': p.tolist(), 'recall_per_class': r.tolist(), 'f1_per_class': f1.tolist(),
        'support': support.tolist(), 'confusion_matrix': cm.tolist(),
    }


@torch.no_grad()
def predict(model, loader, device, use_amp):
    model.eval()
    total_loss, n = 0.0, 0
    all_probs, all_labels = [], []
    for input_ids, attention, labels in loader:
        input_ids, attention, labels = input_ids.to(device), attention.to(device), labels.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(input_ids, attention)
        logits = logits.float()
        total_loss += F.cross_entropy(logits, labels, reduction='sum').item()
        n += labels.size(0)
        all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        all_labels.append(labels.cpu().numpy())
    probs = np.concatenate(all_probs)
    return total_loss / n, probs, probs.argmax(axis=1), np.concatenate(all_labels)


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def train_model(cfg, splits, seed, base_model=None, xi=None, device=None, smoke=False, verbose=True):
    """Fine-tune on the training split; select the best epoch on the VALIDATION split only.

    Returns (model with the best weights, tokenizer, history, best_epoch). The test split is never touched here.
    smoke=True runs a tiny 1-epoch check of the whole pipeline (256 train / 128 val samples).
    """
    device = device or get_device()
    use_amp = bool(cfg['fp16']) and device.type == 'cuda'
    base = str(base_model or cfg['base_model'])
    set_seed(seed)

    train_df, val_df = splits['train'], splits['val']
    epochs = cfg['epochs']
    if smoke:
        train_df = train_df.sample(min(256, len(train_df)), random_state=seed)
        val_df = val_df.sample(min(128, len(val_df)), random_state=seed)
        epochs = 1

    tokenizer = AutoTokenizer.from_pretrained(base)
    train_loader = make_loader(train_df, tokenizer, cfg, shuffle=True, seed=seed)
    val_loader = make_loader(val_df, tokenizer, cfg, shuffle=False, batch_size=64)

    model = AraBertClsClassifier(base, num_labels=2, dropout=cfg['dropout']).to(device)
    total_steps = len(train_loader) * epochs
    optimizer, scheduler = build_optimizer(model, cfg, total_steps, xi)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    if verbose:
        print(f'seed={seed} | steps/epoch={len(train_loader)} total={total_steps} '
              f'warm-up={int(total_steps * cfg["warmup_prop"])} | base={base}')

    history, best_key, best_epoch, best_state = [], None, 0, None
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for input_ids, attention, labels in train_loader:
            input_ids, attention, labels = input_ids.to(device), attention.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids, attention)
            loss = F.cross_entropy(logits.float(), labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['clip'])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item() * labels.size(0)
            seen += labels.size(0)

        val_loss, _, val_preds, val_labels = predict(model, val_loader, device, use_amp)
        val = compute_metrics(val_labels, val_preds)
        record = {'epoch': epoch, 'train_loss': running / seen, 'val_loss': val_loss,
                  'val_accuracy': val['accuracy'], 'val_error_rate_pct': val['error_rate_pct'],
                  'val_macro_f1': val['macro_f1']}
        history.append(record)
        # best epoch = lowest validation error rate (the paper's metric); ties -> lower validation loss
        key = (record['val_error_rate_pct'], record['val_loss'])
        if best_key is None or key < best_key:
            best_key, best_epoch = key, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f'epoch {epoch}/{epochs}: train_loss={record["train_loss"]:.4f} val_loss={val_loss:.4f} '
                  f'val_err={record["val_error_rate_pct"]:.2f}% val_f1={val["macro_f1"]:.4f} '
                  f'({(time.time() - start) / 60:.1f} min)')

    model.load_state_dict(best_state)
    if verbose:
        print(f'Best epoch on validation: {best_epoch}')
    return model, tokenizer, history, best_epoch


def test_model(model, tokenizer, test_df, cfg, device=None):
    """Evaluate on the TEST split. Call this once per trained model, after every choice has been made."""
    device = device or get_device()
    use_amp = bool(cfg['fp16']) and device.type == 'cuda'
    loader = make_loader(test_df, tokenizer, cfg, shuffle=False, batch_size=64)
    loss, probs, preds, labels = predict(model, loader, device, use_amp)
    metrics = compute_metrics(labels, preds)
    metrics['loss'] = float(loss)
    return metrics, preds, probs


# --------------------------------------------------------------------------------------
# Saving results
# --------------------------------------------------------------------------------------
def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))


def make_result(variant, seed, cfg, history, best_epoch, test_metrics, extra=None):
    result = {'variant': variant, 'seed': seed, 'best_epoch': best_epoch, 'history': history,
              'val': history[best_epoch - 1], 'test': test_metrics, 'config': cfg}
    if extra:
        result.update(extra)
    return result


def run_experiment(cfg, splits, variant, seed, out_dir, base_model=None, xi=None, device=None):
    """Train + test one model and save `<variant>_seed<seed>.json`. Skips the run if the file already exists
    (so a long experiment can be resumed after a Colab disconnect)."""
    path = Path(out_dir) / f'{variant}_seed{seed}.json'
    if path.exists():
        print(f'[skip] {path.name} already exists')
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    model, tokenizer, history, best_epoch = train_model(cfg, splits, seed, base_model, xi, device)
    test_metrics, _, _ = test_model(model, tokenizer, splits['test'], cfg, device)
    result = make_result(variant, seed, {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
                         history, best_epoch, test_metrics,
                         extra={'base_model': str(base_model or cfg['base_model'])})
    save_json(path, result)
    del model
    free_gpu()
    return result


# --------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------
def plot_training_curves(history, best_epoch, path, title='AraBERT'):
    import matplotlib.pyplot as plt
    ep = [h['epoch'] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(ep, [h['train_loss'] for h in history], marker='o', label='train')
    axes[0].plot(ep, [h['val_loss'] for h in history], marker='o', label='validation')
    axes[0].axvline(best_epoch, color='gray', ls='--', label=f'best epoch ({best_epoch})')
    axes[0].set_title(f'{title} - loss'); axes[0].set_xlabel('epoch'); axes[0].legend()
    axes[1].plot(ep, [h['val_error_rate_pct'] for h in history], marker='o', color='tab:red', label='val error rate (%)')
    axes[1].set_title(f'{title} - validation error rate (%)'); axes[1].set_xlabel('epoch'); axes[1].legend()
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=200)
    plt.show()


def plot_confusion_matrix(cm, path, title='Test confusion matrix'):
    import matplotlib.pyplot as plt
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(LABEL_NAMES); ax.set_yticklabels(LABEL_NAMES)
    ax.set_xlabel('Predicted label'); ax.set_ylabel('True label'); ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{cm[i, j]:,}', ha='center', va='center',
                    color='white' if cm[i, j] > cm.max() / 2 else 'black', fontweight='bold')
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=200)
    plt.show()


class MLMCollator:
    """BERT masked-language-model batches (own implementation of the original BERT recipe).

    15% of the non-special tokens are selected; of those, 80% become [MASK], 10% become a random token and
    10% are left unchanged. `labels` holds the original id at the selected positions and -100 elsewhere.
    At least one token per batch is always selected (otherwise the loss would be NaN).
    """

    def __init__(self, tokenizer, vocab_size, mlm_prob=0.15):
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.cls_id, self.sep_id, self.mask_id = tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.mask_token_id
        self.vocab_size = vocab_size
        self.mlm_prob = mlm_prob

    def __call__(self, batch):
        longest = max(len(ids) for ids in batch)
        input_ids = torch.full((len(batch), longest), self.pad_id, dtype=torch.long)
        attention = torch.zeros((len(batch), longest), dtype=torch.long)
        for i, ids in enumerate(batch):
            input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention[i, :len(ids)] = 1
        labels = input_ids.clone()

        special = (input_ids == self.pad_id) | (input_ids == self.cls_id) | (input_ids == self.sep_id)
        probs = torch.full(input_ids.shape, self.mlm_prob).masked_fill(special, 0.0)
        selected = torch.bernoulli(probs).bool()
        if not selected.any():                                   # never return an all-ignored batch
            candidates = (~special).nonzero()
            r, c = candidates[torch.randint(len(candidates), (1,))][0]
            selected[r, c] = True
        labels[~selected] = -100

        to_mask = torch.bernoulli(torch.full(input_ids.shape, 0.8)).bool() & selected
        input_ids[to_mask] = self.mask_id
        to_random = torch.bernoulli(torch.full(input_ids.shape, 0.5)).bool() & selected & ~to_mask
        random_ids = torch.randint(self.vocab_size, input_ids.shape, dtype=torch.long)
        input_ids[to_random] = random_ids[to_random]
        return {'input_ids': input_ids, 'attention_mask': attention, 'labels': labels}


# --------------------------------------------------------------------------------------
# Bonus: within-task further pre-training (paper Sec. 4.2 and 5.4.1), masked language modelling only
# --------------------------------------------------------------------------------------
def further_pretrain_mlm(texts, base_model, out_dir, epochs=3, batch_size=32, max_len=128, lr=5e-5,
                         warmup_prop=0.1, mlm_prob=0.15, weight_decay=0.01, seed=42, device=None, fp16=True):
    """Continue masked-language-model pre-training of the encoder on the TRAINING texts only.

    Paper settings (Sec. 5.2): batch 32, max length 128, lr 5e-5, 10% warm-up. The paper trains 100k steps with
    MLM + next-sentence prediction; here we run a few epochs of MLM only (see notebook 04 for the reason).
    Saves the adapted model and tokenizer to `out_dir`.
    """
    device = device or get_device()
    use_amp = fp16 and device.type == 'cuda'
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForMaskedLM.from_pretrained(base_model).to(device)

    enc = tokenizer(list(map(str, texts)), truncation=True, max_length=max_len, add_special_tokens=True,
                    verbose=False)['input_ids']
    features = list(enc)
    collator = MLMCollator(tokenizer, model.config.vocab_size, mlm_prob)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(features, batch_size=batch_size, shuffle=True, collate_fn=collator, generator=gen)

    total_steps = len(loader) * epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(warmup_prop * total_steps), total_steps)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    print(f'MLM further pre-training: {len(features)} texts, {len(loader)} steps/epoch, total {total_steps}')

    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running, n_batches = 0.0, 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            assert torch.isfinite(loss), 'MLM loss is not finite'
            running += loss.item()
            n_batches += 1
        print(f'MLM epoch {epoch}/{epochs}: loss={running / n_batches:.4f} ({(time.time() - start) / 60:.1f} min)')

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    del model
    free_gpu()
    return str(out_dir)


# --------------------------------------------------------------------------------------
# Demo helpers
# --------------------------------------------------------------------------------------
def save_demo_model(model, tokenizer, cfg, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / 'classifier_state.pt')
    tokenizer.save_pretrained(out_dir)
    meta = {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}
    save_json(out_dir / 'meta.json', meta)


def load_demo_model(model_dir, device=None):
    device = device or get_device()
    model_dir = Path(model_dir)
    with open(model_dir / 'meta.json', encoding='utf-8') as f:
        meta = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AraBertClsClassifier(meta['base_model'], num_labels=2, dropout=meta['dropout'])
    model.load_state_dict(torch.load(model_dir / 'classifier_state.pt', map_location='cpu'))
    return model.to(device).eval(), tokenizer, meta


@torch.no_grad()
def predict_texts(model, tokenizer, texts, meta, device=None):
    """Probabilities [negative, positive] for a list of raw review strings."""
    device = device or next(model.parameters()).device
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    raw = tokenizer(list(texts), add_special_tokens=False, truncation=False, verbose=False)['input_ids']
    batch = [([cls_id] + head_tail_ids(t, meta['max_len'], meta['head_len'], meta['tail_len']) + [sep_id], 0)
             for t in raw]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    input_ids, attention, _ = PadCollator(pad_id)(batch)
    logits = model(input_ids.to(device), attention.to(device))
    return torch.softmax(logits.float(), dim=-1).cpu().numpy()
