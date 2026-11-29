"""Quick sanity tests (no GPU, no internet): python -m pytest tests -q"""
import sys
from pathlib import Path

import pytest
import torch
from transformers import BertConfig, BertModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import finetune as ft  # noqa: E402


def test_head_tail_keeps_short_texts_unchanged():
    ids = list(range(100))
    assert ft.head_tail_ids(ids, 512, 128, 382) == ids


def test_head_tail_long_text():
    ids = list(range(1000))
    out = ft.head_tail_ids(ids, 512, 128, 382)
    assert len(out) == 510                      # 512 - [CLS] - [SEP]
    assert out[:128] == ids[:128] and out[-382:] == ids[-382:]


def test_head_tail_small_budget():
    out = ft.head_tail_ids(list(range(500)), 128, 32, 94)
    assert len(out) == 126 and out[:32] == list(range(32)) and out[-94:] == list(range(406, 500))


def test_stlr_shape():
    total = 1000
    assert ft.stlr_factor(0, total) == pytest.approx(1 / 32)          # starts at lr/ratio
    assert ft.stlr_factor(100, total) == pytest.approx(1.0)           # peak at the end of warm-up (10%)
    assert ft.stlr_factor(total, total) == pytest.approx(1 / 32)      # ends at lr/ratio
    assert ft.stlr_factor(50, total) < ft.stlr_factor(100, total)
    assert ft.stlr_factor(500, total) > ft.stlr_factor(900, total)


def test_compute_metrics():
    m = ft.compute_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert m['accuracy'] == 0.75 and m['error_rate_pct'] == 25.0
    assert m['confusion_matrix'] == [[1, 1], [0, 2]]


@pytest.fixture(scope='module')
def tiny_model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp('tiny_bert')
    cfg = BertConfig(vocab_size=100, hidden_size=32, num_hidden_layers=12, num_attention_heads=2,
                     intermediate_size=64, max_position_embeddings=64)
    BertModel(cfg).save_pretrained(d)
    return str(d)


def test_layerwise_groups(tiny_model_dir):
    model = ft.AraBertClsClassifier(tiny_model_dir, 2, 0.1)
    groups = ft.layerwise_param_groups(model, 2e-5, 0.95)
    assert len(groups) == 14                                  # classifier + 12 blocks + embeddings
    lrs = {g['name']: g['lr'] for g in groups}
    assert lrs['classifier'] == pytest.approx(2e-5) and lrs['layer_11'] == pytest.approx(2e-5)
    assert lrs['layer_10'] == pytest.approx(2e-5 * 0.95)
    assert lrs['layer_0'] == pytest.approx(2e-5 * 0.95 ** 11)
    assert lrs['embeddings'] == pytest.approx(2e-5 * 0.95 ** 12)
    n_params = sum(len(g['params']) for g in groups)
    assert n_params == len(list(model.parameters()))          # every parameter is in exactly one group


def test_forward_and_one_step(tiny_model_dir):
    model = ft.AraBertClsClassifier(tiny_model_dir, 2, 0.1)
    assert model.encoder.pooler is None
    x = torch.randint(1, 100, (4, 10))
    mask = torch.ones_like(x)
    logits = model(x, mask)
    assert logits.shape == (4, 2)
    cfg = dict(ft.PAPER_CFG)
    opt, sch = ft.build_optimizer(model, cfg, total_steps=10)
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 0, 1]))
    loss.backward()
    opt.step(); sch.step()


class _Tok:
    pad_token_id, cls_token_id, sep_token_id, mask_token_id = 0, 2, 3, 4


def test_mlm_collator_masks_about_15_percent_and_never_specials():
    torch.manual_seed(0)
    coll = ft.MLMCollator(_Tok(), vocab_size=100, mlm_prob=0.15)
    batch = [[2] + list(range(5, 60)) + [3] for _ in range(64)] + [[2, 7, 3]]
    out = coll(batch)
    labels, ids, att = out['labels'], out['input_ids'], out['attention_mask']
    selected = labels != -100
    n_real = int(((att == 1) & (labels != 0)).sum())
    assert 0.10 < selected.sum().item() / n_real < 0.20
    assert not selected[att == 0].any()                      # padding is never selected
    assert not (selected & ((labels == 2) | (labels == 3))).any()   # [CLS]/[SEP] are never selected
    assert (ids[selected] == 4).float().mean() > 0.6         # most selected tokens became [MASK]


def test_mlm_collator_always_selects_something():
    coll = ft.MLMCollator(_Tok(), vocab_size=100, mlm_prob=0.0)
    out = coll([[2, 7, 3]])
    assert (out['labels'] != -100).sum() == 1
