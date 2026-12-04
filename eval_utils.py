"""
Evaluation, character-aligned activation collection across mismatched tokenizers,
and batched greedy decoding utilities.
"""

import math
import random
import re
from contextlib import contextmanager
import numpy as np
import torch
import torch.nn.functional as F
from facts_data import Fact


def find_subject_last_token_idx(tokenizer, template: str, subject: str) -> tuple[list[int], int]:
    pre, post = template.split("{}")
    ids_sub = tokenizer.encode(pre + subject, add_special_tokens=True)
    ids_full = tokenizer.encode(pre + subject + post, add_special_tokens=True)
    if ids_full[: len(ids_sub)] == ids_sub:
        return ids_full, len(ids_sub) - 1

    full_text = pre + subject + post
    enc = tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=True)
    target_end = len(pre) + len(subject)
    best_idx = len(enc["input_ids"]) - 1
    for i, (s, e) in enumerate(enc["offset_mapping"]):
        if e > s and s < target_end <= e:
            best_idx = i
            break
    return enc["input_ids"], best_idx


def _left_pad_batch(seqs: list[list[int]], pad_id: int, device: torch.device):
    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        pad_len = max_len - len(s)
        input_ids[i, pad_len:] = torch.tensor(s, dtype=torch.long, device=device)
        attn_mask[i, pad_len:] = 1
    pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp(min=0)
    return input_ids, attn_mask, pos_ids


def check_answer_match(generated: str, fact: Fact) -> bool:
    first_line = generated.lstrip().split("\n")[0].strip()
    cleaned = re.sub(r'^["\'`\s]+', "", first_line)
    candidates = (fact.answer,) + fact.aliases

    for cand in candidates:
        if len(cand) <= 2 and fact.relation == "element_symbol":
            if re.match(r"^(?:is\s+)?(" + re.escape(cand) + r")(?=$|[\s.,;:!?)])", cleaned):
                return True
        else:
            clause = cleaned[:60]
            if re.search(r"(?<![A-Za-z0-9])" + re.escape(cand) + r"(?![A-Za-z0-9])", clause, flags=re.IGNORECASE):
                return True
    return False


@torch.no_grad()
def batched_greedy_generate(
    model,
    tokenizer,
    seqs: list[list[int]],
    max_new_tokens: int = 8,
    batch_size: int = 64,
) -> list[str]:
    if not seqs:
        return []
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    results: list[str] = []

    for start in range(0, len(seqs), batch_size):
        sub_seqs = seqs[start : start + batch_size]
        inp_ids, attn_mask, pos_ids = _left_pad_batch(sub_seqs, pad_id, device)
        bsz = len(sub_seqs)

        out = model(input_ids=inp_ids, attention_mask=attn_mask, position_ids=pos_ids, use_cache=True)
        cache = out.cache
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen_tokens = [next_tok]

        cur_mask = attn_mask
        cur_pos = pos_ids[:, -1:] + 1
        for _ in range(max_new_tokens - 1):
            cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
            out = model(input_ids=next_tok, attention_mask=cur_mask, position_ids=cur_pos, cache=cache, use_cache=True)
            cache = out.cache
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen_tokens.append(next_tok)
            cur_pos = cur_pos + 1

        gen_mat = torch.cat(gen_tokens, dim=-1).cpu().tolist()
        for row in gen_mat:
            if tokenizer.eos_token_id in row:
                row = row[: row.index(tokenizer.eos_token_id)]
            results.append(tokenizer.decode(row, skip_special_tokens=True))

    return results


@torch.no_grad()
def evaluate_facts(model, tokenizer, facts: list[Fact], max_new_tokens: int = 8) -> tuple[list[bool], float]:
    if not facts:
        return [], 0.0
    seqs = [find_subject_last_token_idx(tokenizer, f.template, f.subject)[0] for f in facts]
    gens = batched_greedy_generate(model, tokenizer, seqs, max_new_tokens=max_new_tokens, batch_size=64)
    hits = [check_answer_match(g, f) for g, f in zip(gens, facts)]
    return hits, float(np.mean(hits))


@torch.no_grad()
def compute_perplexity(model, tokenizer, paragraphs: list[str]) -> float:
    device = next(model.parameters()).device
    total_nll = 0.0
    total_tokens = 0
    loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")

    for text in paragraphs:
        ids = tokenizer.encode(text, add_special_tokens=True)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = model(input_ids=inp, use_cache=False)
        logits = out.logits[0, :-1, :].to(torch.float32)
        targets = inp[0, 1:]
        nll = loss_fn(logits, targets).item()
        if math.isnan(nll) or math.isinf(nll):
            return float("inf")
        total_nll += nll
        total_tokens += targets.numel()

    return math.exp(min(total_nll / max(total_tokens, 1), 50.0))


@torch.no_grad()
def collect_aligned_mlp_activations(
    donor_model,
    donor_tok,
    donor_layer_idx: int,
    host_model,
    host_tok,
    host_layer_idx: int,
    texts: list[str],
) -> dict[str, torch.Tensor]:
    """
    Runs paired sentences through donor and host models, aligning words that end at
    identical character positions so differing BPE tokenizers match cleanly.
    Returns normalized vectors entering each MLP (U_donor, U_host) and vectors leaving
    the host MLP (dZ_host).
    """
    dev_d = next(donor_model.parameters()).device
    dev_h = next(host_model.parameters()).device

    d_layer = donor_model.model.layers[donor_layer_idx]
    h_layer = host_model.model.layers[host_layer_idx]
    eps_d = d_layer.post_attention_layernorm.variance_epsilon
    eps_h = h_layer.post_attention_layernorm.variance_epsilon

    U_d_list, U_h_list, dZ_h_list = [], [], []
    buf = {}

    def make_pre_norm_hook(key, eps):
        def hook(mod, args):
            z = args[0].detach().to(torch.float32)
            buf[f"U_{key}"] = (z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + eps))[0].cpu()
        return hook

    h1 = d_layer.post_attention_layernorm.register_forward_pre_hook(make_pre_norm_hook("d", eps_d))
    h2 = h_layer.post_attention_layernorm.register_forward_pre_hook(make_pre_norm_hook("h", eps_h))
    h3 = h_layer.mlp.register_forward_hook(lambda mod, args, out: buf.update(dZ_h=out.detach().to(torch.float32)[0].cpu()))

    try:
        for text in texts:
            enc_d = donor_tok(text, return_offsets_mapping=True, add_special_tokens=True)
            enc_h = host_tok(text, return_offsets_mapping=True, add_special_tokens=True)

            end_d = {e: i for i, (s, e) in enumerate(enc_d["offset_mapping"]) if e > s}
            end_h = {e: i for i, (s, e) in enumerate(enc_h["offset_mapping"]) if e > s}
            shared_ends = sorted(set(end_d) & set(end_h))
            if not shared_ends:
                continue

            idx_d = [end_d[e] for e in shared_ends]
            idx_h = [end_h[e] for e in shared_ends]

            donor_model(input_ids=torch.tensor([enc_d["input_ids"]], device=dev_d), use_cache=False)
            host_model(input_ids=torch.tensor([enc_h["input_ids"]], device=dev_h), use_cache=False)

            U_d_list.append(buf["U_d"][idx_d])
            U_h_list.append(buf["U_h"][idx_h])
            dZ_h_list.append(buf["dZ_h"][idx_h])
    finally:
        h1.remove()
        h2.remove()
        h3.remove()

    return {
        "U_donor": torch.cat(U_d_list, dim=0),
        "U_host": torch.cat(U_h_list, dim=0),
        "dZ_host": torch.cat(dZ_h_list, dim=0),
    }


def filter_decontaminated_passages(passages: list[str], forbidden_facts: list[Fact]) -> list[str]:
    """Removes any passage mentioning held-out test subjects or answers."""
    terms = set()
    for f in forbidden_facts:
        for ans in (f.answer,) + f.aliases:
            if len(ans) >= 3:
                terms.add(ans.lower())
        if len(f.subject) >= 4:
            terms.add(f.subject.lower())

    pattern = re.compile(
        r"(?<![a-z0-9])(?:" + "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)) + r")(?![a-z0-9])",
        flags=re.IGNORECASE,
    )
    return [p for p in passages if not pattern.search(p)]


def build_token_batches(tokenizer, passages: list[str], seq_len: int, num_steps: int, batch_size: int, seed: int):
    eos = tokenizer.eos_token_id
    stream = []
    shuffled = passages[:]
    random.Random(seed).shuffle(shuffled)
    for p in shuffled:
        stream.extend(tokenizer.encode(p, add_special_tokens=True) + [eos])

    chunks = [stream[i : i + seq_len] for i in range(0, len(stream) - seq_len, seq_len // 2)]
    batches = []
    for step in range(num_steps):
        rows = [chunks[(step * batch_size + b) % len(chunks)] for b in range(batch_size)]
        batches.append(torch.tensor(rows, dtype=torch.long))
    return batches


@torch.no_grad()
def sample_rollouts(model, prefix_batch: torch.Tensor, gen_len: int = 64, temperature: float = 0.8) -> torch.Tensor:
    """Samples continuations from `model` starting from `prefix_batch` for on-policy distillation."""
    model.eval()
    dev = next(model.parameters()).device
    inp = prefix_batch.to(dev)
    out = model(input_ids=inp, use_cache=True)
    cache = out.cache

    logits = out.logits[:, -1, :].float() / max(temperature, 1e-4)
    top_v, top_i = torch.topk(logits, k=40, dim=-1)
    next_tok = torch.gather(top_i, -1, torch.multinomial(F.softmax(top_v, dim=-1), 1))
    generated = [inp, next_tok]

    for _ in range(gen_len - 1):
        out = model(input_ids=next_tok, cache=cache, use_cache=True)
        cache = out.cache
        logits = out.logits[:, -1, :].float() / max(temperature, 1e-4)
        top_v, top_i = torch.topk(logits, k=40, dim=-1)
        next_tok = torch.gather(top_i, -1, torch.multinomial(F.softmax(top_v, dim=-1), 1))
        generated.append(next_tok)

    return torch.cat(generated, dim=1).cpu()


@contextmanager
def patched_mlp_layers(host_model, layer_patches: dict[int, dict[str, torch.Tensor]]):
    saved = {}
    for l_idx, w in layer_patches.items():
        layer = host_model.model.layers[l_idx]
        dt = layer.mlp.down_proj.weight.dtype
        dev = layer.mlp.down_proj.weight.device
        saved[l_idx] = {
            "norm": layer.post_attention_layernorm.weight.data.clone(),
            "gate": layer.mlp.gate_proj.weight.data.clone(),
            "up": layer.mlp.up_proj.weight.data.clone(),
            "down": layer.mlp.down_proj.weight.data.clone(),
        }
        layer.post_attention_layernorm.weight.data.copy_(w["norm_weight"].to(dev, dt))
        layer.mlp.gate_proj.weight.data.copy_(w["gate_weight"].to(dev, dt))
        layer.mlp.up_proj.weight.data.copy_(w["up_weight"].to(dev, dt))
        layer.mlp.down_proj.weight.data.copy_(w["down_weight"].to(dev, dt))
    try:
        yield
    finally:
        for l_idx, orig in saved.items():
            layer = host_model.model.layers[l_idx]
            layer.post_attention_layernorm.weight.data.copy_(orig["norm"])
            layer.mlp.gate_proj.weight.data.copy_(orig["gate"])
            layer.mlp.up_proj.weight.data.copy_(orig["up"])
            layer.mlp.down_proj.weight.data.copy_(orig["down"])
