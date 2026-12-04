"""
Transplanting 4 middle MLP layers (L6..L9) from Qwen/Qwen2.5-1.5B into unsloth/Llama-3.2-1B.

Reproduces the full progression from the blog post:
  1. Sanity check: deleting the 4 layers (`0.0%` recall)
  2. Progressive zero-training weight alignment:
       - SVD rotation + variance scale (`~17.6%`)
       - Correlation-damped output scale (`~33.8%`)
       - Top-256 PCA subspace projection (`~44.1%`)
       - Ridge regression alignment (`~51.5%`)
  3. Lightweight rank-64 adapter calibration (frozen Qwen weights):
       - Static WikiText distillation (`~69.1%`)
       - On-policy rollout distillation / GKD (`~75.0%`)
       - Sanity check: zeroing out frozen Qwen weights afterward (`~7-12%`)
"""

import copy
import json
import math
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from alignment import LowRankMLPAdapter, align_mlp_weights
from eval_utils import (
    build_token_batches,
    collect_aligned_mlp_activations,
    compute_perplexity,
    evaluate_facts,
    filter_decontaminated_passages,
    patched_mlp_layers,
    sample_rollouts,
)
from facts_data import CALIBRATION_PARAGRAPHS, build_facts

DONOR_MODEL = "Qwen/Qwen2.5-1.5B"
HOST_MODEL = "unsloth/Llama-3.2-1B"
TARGET_LAYERS = [6, 7, 8, 9]  # 4 middle MLP layers out of Llama's 16
SEED = 42


def map_host_to_donor_layer(host_layer_idx: int) -> int:
    return int(round(host_layer_idx * 27.0 / 15.0))


def build_progressive_transplant(
    donor_mod,
    donor_tok,
    host_mod,
    host_tok,
    calib_texts: list[str],
    method: str,
    pca_rank: int = 256,
) -> dict[int, dict[str, torch.Tensor]]:
    """
    Progressively aligns and installs each donor MLP layer into `host_mod` one by one,
    so each subsequent layer calibrates against any drift introduced by earlier swapped layers.
    """
    saved_orig = {}
    for l_idx in TARGET_LAYERS:
        lyr = host_mod.model.layers[l_idx]
        saved_orig[l_idx] = {
            "norm": lyr.post_attention_layernorm.weight.data.clone(),
            "gate": lyr.mlp.gate_proj.weight.data.clone(),
            "up": lyr.mlp.up_proj.weight.data.clone(),
            "down": lyr.mlp.down_proj.weight.data.clone(),
        }

    patches = {}
    try:
        for l_idx in TARGET_LAYERS:
            d_idx = map_host_to_donor_layer(l_idx)
            acts = collect_aligned_mlp_activations(donor_mod, donor_tok, d_idx, host_mod, host_tok, l_idx, calib_texts)
            patch = align_mlp_weights(
                donor_mod.model.layers[d_idx],
                host_mod.model.layers[l_idx],
                U_donor=acts["U_donor"],
                U_host=acts["U_host"],
                dZ_host=acts["dZ_host"],
                method=method,
                pca_rank=pca_rank,
            )
            patches[l_idx] = patch

            # Install into host_mod before calibrating the next layer in TARGET_LAYERS
            lyr = host_mod.model.layers[l_idx]
            lyr.post_attention_layernorm.weight.data.copy_(patch["norm_weight"])
            lyr.mlp.gate_proj.weight.data.copy_(patch["gate_weight"])
            lyr.mlp.up_proj.weight.data.copy_(patch["up_weight"])
            lyr.mlp.down_proj.weight.data.copy_(patch["down_weight"])
    finally:
        for l_idx, orig in saved_orig.items():
            lyr = host_mod.model.layers[l_idx]
            lyr.post_attention_layernorm.weight.data.copy_(orig["norm"])
            lyr.mlp.gate_proj.weight.data.copy_(orig["gate"])
            lyr.mlp.up_proj.weight.data.copy_(orig["up"])
            lyr.mlp.down_proj.weight.data.copy_(orig["down"])

    return patches


def calibrate_adapters(
    student_mod,
    teacher_mod,
    host_tok,
    layer_patches: dict[int, dict[str, torch.Tensor]],
    static_batches: list[torch.Tensor],
    prefix_pool: list[list[int]],
    eval_wiki_test: list[str],
    test_facts,
    on_policy: bool = False,
    steps: int = 80,
    lr: float = 2.5e-4,
    adapter_rank: int = 64,
) -> dict:
    dev = next(student_mod.parameters()).device
    for p in student_mod.parameters():
        p.requires_grad_(False)

    orig_mlps, orig_norms, bf16_params = {}, {}, []
    for l_idx in TARGET_LAYERS:
        lyr = student_mod.model.layers[l_idx]
        orig_mlps[l_idx] = lyr.mlp
        orig_norms[l_idx] = lyr.post_attention_layernorm.weight.data.clone()

        transplanted_mlp = copy.deepcopy(lyr.mlp)
        w = layer_patches[l_idx]
        dt = transplanted_mlp.down_proj.weight.dtype
        lyr.post_attention_layernorm.weight.data.copy_(w["norm_weight"].to(dev, dt))
        transplanted_mlp.gate_proj.weight.data.copy_(w["gate_weight"].to(dev, dt))
        transplanted_mlp.up_proj.weight.data.copy_(w["up_weight"].to(dev, dt))
        transplanted_mlp.down_proj.weight.data.copy_(w["down_weight"].to(dev, dt))

        wrapped = LowRankMLPAdapter(transplanted_mlp, d_model=2048, rank=adapter_rank, seed=SEED + l_idx)
        lyr.mlp = wrapped
        bf16_params.extend(wrapped.adapter_parameters())

    fp32_master = [nn.Parameter(p.detach().float()) for p in bf16_params]
    opt = torch.optim.AdamW(fp32_master, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / 12 if s < 12 else 0.5 * (1.0 + math.cos(math.pi * (s - 12) / max(steps - 12, 1)))
    )

    rollout_buffer = []
    batch_size, seq_len = static_batches[0].shape
    prefix_len = len(prefix_pool[0])
    adapters_only_acc = None

    try:
        for step in range(steps):
            if on_policy and (step % 16 == 0):
                rollout_buffer.clear()
                for sub_b in range(4):
                    prefixes = torch.tensor(
                        [prefix_pool[((step + sub_b) * batch_size + b) % len(prefix_pool)] for b in range(batch_size)],
                        dtype=torch.long,
                    )
                    rollout_buffer.append(sample_rollouts(student_mod, prefixes, gen_len=seq_len - prefix_len, temperature=0.8))

            if on_policy and (step % 4 != 3):
                inp = rollout_buffer[step % len(rollout_buffer)].to(dev)
            else:
                inp = static_batches[step].to(dev)

            with torch.no_grad():
                t_lps = F.log_softmax(teacher_mod(input_ids=inp, use_cache=False).logits.float(), dim=-1)
                t_vals, t_idx = torch.topk(t_lps, k=64, dim=-1)
                t_probs = t_vals.exp()

            student_mod.train()
            for p in bf16_params:
                p.grad = None
            s_lps = F.log_softmax(student_mod(input_ids=inp, use_cache=False).logits.float(), dim=-1)
            kl_loss = (t_probs * (t_vals - torch.gather(s_lps, -1, t_idx))).sum(-1).mean()
            kl_loss.backward()

            for p_bf, p_fp in zip(bf16_params, fp32_master):
                p_fp.grad = p_bf.grad.detach().float()
            torch.nn.utils.clip_grad_norm_(fp32_master, 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for p_bf, p_fp in zip(bf16_params, fp32_master):
                    p_bf.copy_(p_fp.to(p_bf.dtype))

        student_mod.eval()
        wiki_ppl = compute_perplexity(student_mod, host_tok, eval_wiki_test)
        hits, acc = evaluate_facts(student_mod, host_tok, test_facts)

        if on_policy:
            # Sanity check: zero out frozen Qwen weights while keeping trained adapters
            for l_idx in TARGET_LAYERS:
                student_mod.model.layers[l_idx].mlp.frozen_mlp.down_proj.weight.data.zero_()
            _, adapters_only_acc = evaluate_facts(student_mod, host_tok, test_facts)
    finally:
        for l_idx in TARGET_LAYERS:
            student_mod.model.layers[l_idx].mlp = orig_mlps[l_idx]
            student_mod.model.layers[l_idx].post_attention_layernorm.weight.data.copy_(orig_norms[l_idx])
        student_mod.eval()

    out = {"wiki_ppl": wiki_ppl, "fact_recall": acc, "hits": int(sum(hits))}
    if adapters_only_acc is not None:
        out["adapters_only_recall"] = adapters_only_acc
    return out


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    t_start = time.time()

    print(f"Loading donor ({DONOR_MODEL}) and host ({HOST_MODEL})...")
    donor_tok = AutoTokenizer.from_pretrained(DONOR_MODEL)
    donor_mod = AutoModelForCausalLM.from_pretrained(DONOR_MODEL, dtype=torch.bfloat16, device_map="mps").eval()

    host_tok = AutoTokenizer.from_pretrained(HOST_MODEL)
    teacher_mod = AutoModelForCausalLM.from_pretrained(HOST_MODEL, dtype=torch.bfloat16, device_map="mps").eval()
    student_mod = AutoModelForCausalLM.from_pretrained(HOST_MODEL, dtype=torch.bfloat16, device_map="mps").eval()

    all_facts = build_facts()
    donor_hits, _ = evaluate_facts(donor_mod, donor_tok, all_facts)
    host_hits, _ = evaluate_facts(teacher_mod, host_tok, all_facts)
    shared_facts = [f for f, dh, hh in zip(all_facts, donor_hits, host_hits) if dh and hh]

    unique_subjects = sorted({f.subject for f in shared_facts})
    random.Random(SEED).shuffle(unique_subjects)
    train_subjects = set(unique_subjects[: int(0.65 * len(unique_subjects))])
    calib_facts = [f for f in shared_facts if f.subject in train_subjects]
    test_facts = [f for f in shared_facts if f.subject not in train_subjects]

    with open("wikitext_cache.json") as f:
        wiki = json.load(f)
    clean_train_wiki = filter_decontaminated_passages(wiki["train"], test_facts)
    eval_wiki_test = wiki["test"][:40]

    # ~80 sample sentences for activation recording (0 overlap with held-out test facts)
    calib_texts = CALIBRATION_PARAGRAPHS + clean_train_wiki[:16] + [
        f"{f.template.format(f.subject)} {f.answer}." for f in calib_facts[:40]
    ]

    intact_ppl = compute_perplexity(teacher_mod, host_tok, eval_wiki_test)
    _, intact_acc = evaluate_facts(teacher_mod, host_tok, test_facts)
    print(f"\nIntact Llama-3.2-1B -> WikiText-2 PPL: {intact_ppl:.2f} | Held-Out Recall ({len(test_facts)} facts): {100*intact_acc:.1f}%\n")

    results = {
        "models": {"donor": DONOR_MODEL, "host": HOST_MODEL, "swapped_layers": TARGET_LAYERS},
        "intact_host": {"wiki_ppl": intact_ppl, "fact_recall": intact_acc, "num_test_facts": len(test_facts)},
        "zero_training": {},
        "adapter_calibration": {},
    }

    # 1. Zero-training progression across L6..L9
    zero_patches = {
        l: {
            "norm_weight": student_mod.model.layers[l].post_attention_layernorm.weight.detach().clone(),
            "gate_weight": student_mod.model.layers[l].mlp.gate_proj.weight.detach().clone(),
            "up_weight": student_mod.model.layers[l].mlp.up_proj.weight.detach().clone(),
            "down_weight": torch.zeros_like(student_mod.model.layers[l].mlp.down_proj.weight),
        }
        for l in TARGET_LAYERS
    }

    print("=== Zero-Training 4-Layer MLP Transplant (L6..L9) ===")
    with patched_mlp_layers(student_mod, zero_patches):
        del_ppl = compute_perplexity(student_mod, host_tok, eval_wiki_test)
        del_hits, del_acc = evaluate_facts(student_mod, host_tok, test_facts)
    results["zero_training"]["deleted"] = {"wiki_ppl": del_ppl, "fact_recall": del_acc, "hits": int(sum(del_hits))}
    print(f"  0. Layers Deleted (sanity check)         | WikiPPL={del_ppl:7.2f} | Recall={100*del_acc:5.1f}% ({sum(del_hits)}/{len(test_facts)})")

    ridge_patches = None
    for idx, (label, method) in enumerate(
        [
            ("SVD Rotation + Variance Scale", "variance_scale"),
            ("Correlation Scaling", "correlation_scale"),
            ("Top-256 PCA Subspace Projection", "pca_subspace"),
            ("Ridge Regression Alignment", "ridge"),
        ],
        start=1,
    ):
        patches = build_progressive_transplant(donor_mod, donor_tok, student_mod, host_tok, calib_texts, method=method, pca_rank=256)
        if method == "ridge":
            ridge_patches = patches
        with patched_mlp_layers(student_mod, patches):
            ppl = compute_perplexity(student_mod, host_tok, eval_wiki_test)
            hits, acc = evaluate_facts(student_mod, host_tok, test_facts)
        results["zero_training"][method] = {"wiki_ppl": ppl, "fact_recall": acc, "hits": int(sum(hits))}
        print(f"  {idx}. {label:37s} | WikiPPL={ppl:7.2f} | Recall={100*acc:5.1f}% ({sum(hits)}/{len(test_facts)})")

    del donor_mod
    torch.mps.empty_cache()

    # 2. Rank-64 adapter calibration (80 steps, frozen Qwen weights)
    print("\n=== Adapter Calibration (80 Steps, Rank-64, Frozen Qwen Weights) ===")
    static_batches = build_token_batches(host_tok, clean_train_wiki, seq_len=128, num_steps=80, batch_size=8, seed=SEED)
    prefix_pool = []
    for txt in clean_train_wiki[:80]:
        ids = host_tok.encode(txt, add_special_tokens=True)
        if len(ids) >= 12:
            prefix_pool.append(ids[:8])
    for f in calib_facts[:40]:
        ids = host_tok.encode(f"Note: {f.template.format(f.subject)} {f.answer}.", add_special_tokens=True)
        if len(ids) >= 8:
            prefix_pool.append(ids[:8])
    random.Random(SEED).shuffle(prefix_pool)

    res_static = calibrate_adapters(
        student_mod, teacher_mod, host_tok, ridge_patches,
        static_batches, prefix_pool, eval_wiki_test, test_facts, on_policy=False, lr=2e-4,
    )
    results["adapter_calibration"]["static_wikitext"] = res_static
    print(f"  Static WikiText-2 Distillation           | WikiPPL={res_static['wiki_ppl']:7.2f} | Recall={100*res_static['fact_recall']:5.1f}% ({res_static['hits']}/{len(test_facts)})")

    res_gkd = calibrate_adapters(
        student_mod, teacher_mod, host_tok, ridge_patches,
        static_batches, prefix_pool, eval_wiki_test, test_facts, on_policy=True, lr=2.5e-4,
    )
    results["adapter_calibration"]["on_policy_gkd"] = res_gkd
    print(f"  On-Policy Rollout Distillation (GKD)     | WikiPPL={res_gkd['wiki_ppl']:7.2f} | Recall={100*res_gkd['fact_recall']:5.1f}% ({res_gkd['hits']}/{len(test_facts)})")
    print(f"  Sanity Check: Adapters Alone (Qwen = 0)  | Recall={100*res_gkd['adapters_only_recall']:5.1f}%")

    with open("results.json", "w") as fp:
        json.dump(results, fp, indent=2)
    print(f"\nFinished in {time.time() - t_start:.1f}s. Saved metrics to results.json.")


if __name__ == "__main__":
    main()
