"""neura-rea v0.2: a small MCP server for poking inside GPT-2 small.

Tools
  load_model        load gpt2 once (safe to call twice)
  tokenize          show exactly how text is split into tokens
  run_prompt        top-k next-word predictions (probabilities AND logits)
  ablate_head       switch off one head; compare it against ALL 144 heads
  sweep_heads       rank every head by effect on a tracked word
  show_attention    where does one head look?
  set_mean_corpus   choose the sentences used for mean-ablation

Design notes
  * Never print() to stdout: MCP uses stdout. Use log() (stderr).
  * Tools never raise: errors come back as {"error": "..."} so the agent can
    read them.
  * The control is ALL 144 heads, not a random sample. The sweep for a
    (prompt, mode) pair is cached, so asking about more heads is instant.
"""
import functools
import statistics
import sys
import traceback

import torch

try:  # mcp 2.x
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP

from transformer_lens.model_bridge import TransformerBridge

VERSION = "0.2"
MAX_PROMPT_TOKENS = 256
MAX_CACHED_SWEEPS = 4

mcp = FastMCP("neura-rea")
STATE = {
    "model": None,
    "name": None,
    "mean_z": None,      # tensor [layers, heads, d_head], cached
    "sweeps": {},        # (prompt, mode) -> (base_logits, ablated_logits[L,H,V])
}

# Neutral sentences for mean-ablation. Deliberately different from the usual
# test prompts so a mean-ablation result is not tested on its own average.
DEFAULT_MEAN_CORPUS = [
    "The weather today is sunny with a light breeze from the west.",
    "She picked up the phone and called her brother to ask about dinner.",
    "In the early morning the farmers began to load the trucks.",
    "Scientists announced a new method for measuring the age of rocks.",
    "He walked slowly down the road while thinking about what to say.",
    "The company reported higher profits in the third quarter of the year.",
    "After the long meeting everyone went home and rested.",
    "A small bird landed on the fence and began to sing.",
    "The recipe calls for two cups of flour and a pinch of salt.",
    "Students gathered in the library to prepare for the final exam.",
    "The old bridge was closed for repairs during the summer months.",
    "They decided to travel by train because it was cheaper than flying.",
]
STATE["corpus"] = list(DEFAULT_MEAN_CORPUS)


# ---------------------------------------------------------------- helpers
def log(*args):
    print(*args, file=sys.stderr, flush=True)


def safe(fn):
    """Return errors as data instead of raising (clients often hide raises)."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            log(traceback.format_exc())
            return {"error": f"{type(e).__name__}: {e}"}

    return wrapper


def _model():
    if STATE["model"] is None:
        raise ValueError("No model loaded. Call load_model first.")
    return STATE["model"]


def _word(m, token_id):
    return m.tokenizer.decode([int(token_id)])


def _check_prompt(m, prompt, warnings):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt is empty")
    n = len(m.tokenizer.encode(prompt))
    if n > MAX_PROMPT_TOKENS:
        raise ValueError(f"prompt is {n} tokens; the limit is {MAX_PROMPT_TOKENS}")
    if prompt != prompt.rstrip():
        warnings.append(
            "Prompt ends with whitespace. GPT-2 predictions after a trailing "
            "space are usually garbled; remove it."
        )


def _resolve(m, text, label, exact, warnings):
    """Turn a word into the token id we will track."""
    if not isinstance(text, str) or text == "":
        raise ValueError(f"{label} is empty")
    ids = m.tokenizer.encode(text, add_special_tokens=False)
    if not exact and not text.startswith(" "):
        spaced = m.tokenizer.encode(" " + text, add_special_tokens=False)
        if len(spaced) == 1:
            warnings.append(
                f"{label} '{text}' has no leading space. Words in the middle of "
                f"a sentence usually start with one, so I tracked "
                f"{_word(m, spaced[0])!r} instead. Set exact_token=true to "
                f"track {text!r} exactly."
            )
            ids = spaced
    if len(ids) > 1:
        pieces = [_word(m, i) for i in ids]
        warnings.append(
            f"{label} '{text}' is {len(ids)} tokens {pieces}. Only the FIRST "
            f"piece ({pieces[0]!r}) is tracked, which may not reflect the whole word."
        )
    return ids[0]


def _top_tokens(m, logits, k):
    probs = logits.softmax(-1)
    top = probs.topk(k)
    return [
        {
            "token": _word(m, i.item()),
            "prob": round(p.item(), 4),
            "logit": round(logits[i].item(), 3),
        }
        for p, i in zip(top.values, top.indices)
    ]


def _mean_z(m):
    """Average head output over the corpus, for every layer and head."""
    if STATE["mean_z"] is not None:
        return STATE["mean_z"]
    per_layer = [[] for _ in range(m.cfg.n_layers)]
    with torch.no_grad():
        for text in STATE["corpus"]:
            _, cache = m.run_with_cache(text)
            for l in range(m.cfg.n_layers):
                # skip position 0 (start-of-text token has unusual activations)
                per_layer[l].append(cache["z", l][0, 1:, :, :])
    stacked = [torch.cat(chunks, 0).mean(0) for chunks in per_layer]  # each [H, d]
    STATE["mean_z"] = torch.stack(stacked)  # [L, H, d]
    return STATE["mean_z"]


def _hook(head, replacement):
    def hook(z, hook):
        z[:, :, head, :] = replacement
        return z

    return hook


def _get_sweep(m, prompt, mode):
    """Ablate every head once; cache the final-position logits."""
    key = (prompt, mode)
    if key in STATE["sweeps"]:
        return STATE["sweeps"][key]
    L, H = m.cfg.n_layers, m.cfg.n_heads
    mean = _mean_z(m) if mode == "mean" else None
    log(f"Sweeping {L * H} heads ({mode}) ...")
    rows = []
    with torch.no_grad():
        base = m(prompt)[0, -1].float().cpu()
        for l in range(L):
            for h in range(H):
                rep = 0 if mode == "zero" else mean[l, h]
                out = m.run_with_hooks(
                    prompt, fwd_hooks=[(f"blocks.{l}.attn.hook_z", _hook(h, rep))]
                )[0, -1]
                rows.append(out.float().cpu())
    abl = torch.stack(rows).view(L, H, -1)
    if len(STATE["sweeps"]) >= MAX_CACHED_SWEEPS:
        STATE["sweeps"].pop(next(iter(STATE["sweeps"])))
    STATE["sweeps"][key] = (base, abl)
    return base, abl


def _analyze(m, prompt, mode, target, compare_to, exact, warnings):
    if mode not in ("zero", "mean"):
        raise ValueError('mode must be "zero" or "mean"')
    _check_prompt(m, prompt, warnings)
    base, abl = _get_sweep(m, prompt, mode)

    tid = (
        _resolve(m, target, "target", exact, warnings)
        if target
        else int(base.argmax().item())
    )
    cid = _resolve(m, compare_to, "compare_to", exact, warnings) if compare_to else None

    base_lp = base.log_softmax(-1)
    abl_lp = abl.log_softmax(-1)
    kl = (base_lp.exp() * (base_lp - abl_lp)).sum(-1)  # [L, H]

    if cid is None:
        name = f"log-probability of {_word(m, tid)!r}"
        before = base_lp[tid].item()
        after = abl_lp[..., tid]
    else:
        name = f"logit({_word(m, tid)!r}) minus logit({_word(m, cid)!r})"
        before = (base[tid] - base[cid]).item()
        after = abl[..., tid] - abl[..., cid]
    changes = after - before  # [L, H]

    return {
        "base": base,
        "abl": abl,
        "tid": tid,
        "cid": cid,
        "metric_name": name,
        "metric_before": before,
        "changes": changes,
        "kl": kl,
        "tprob_after": abl_lp[..., tid].exp(),
    }


def _control_block(changes, kl, l, h, H):
    flat = changes.flatten()
    idx = l * H + h
    this = flat[idx].item()
    absf = flat.abs()
    others = torch.cat([absf[:idx], absf[idx + 1:]])
    sign = 1.0 if this >= 0 else -1.0
    p95 = torch.quantile(others, 0.95).item()
    klflat = kl.flatten()
    return {
        "heads_compared": int(others.numel()),
        "rank_by_abs_change": f"{int((absf > absf[idx]).sum().item()) + 1} of {absf.numel()}",
        "rank_in_same_direction": f"{int(((flat * sign) > (this * sign)).sum().item()) + 1} of {absf.numel()}",
        "median_abs_change_other_heads": round(statistics.median(others.tolist()), 4),
        "p95_abs_change_other_heads": round(p95, 4),
        "max_abs_change_other_heads": round(others.max().item(), 4),
        "times_the_95th_percentile": round(abs(this) / p95, 2) if p95 > 0 else None,
        "kl_rank": f"{int((klflat > klflat[idx]).sum().item()) + 1} of {klflat.numel()}",
    }


# ------------------------------------------------------------------ tools
@mcp.tool()
@safe
def load_model(name: str = "gpt2") -> dict:
    """Load a model (default gpt2-small). Safe to call more than once."""
    if STATE["model"] is not None and STATE["name"] == name:
        m = STATE["model"]
        return {"loaded": name, "already_loaded": True, "layers": m.cfg.n_layers,
                "heads_per_layer": m.cfg.n_heads, "version": VERSION}
    hf_name = {"gpt2": "openai-community/gpt2"}.get(name, name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Loading {hf_name} on {device} ...")
    m = TransformerBridge.boot_transformers(hf_name, device=device)
    m.enable_compatibility_mode()  # once per model
    STATE.update(model=m, name=name, mean_z=None, sweeps={})
    return {"loaded": name, "device": device, "layers": m.cfg.n_layers,
            "heads_per_layer": m.cfg.n_heads, "version": VERSION}


@mcp.tool()
@safe
def tokenize(text: str) -> dict:
    """Show how text is split into tokens. Note: leading spaces are part of
    tokens (' Paris' and 'Paris' are different tokens)."""
    m = _model()
    if not text:
        raise ValueError("text is empty")
    ids = m.tokenizer.encode(text, add_special_tokens=False)
    return {
        "text": text,
        "n_tokens": len(ids),
        "tokens": [{"id": i, "token": _word(m, i)} for i in ids],
        "note": "The model also prepends a <|endoftext|> start token to prompts.",
    }


@mcp.tool()
@safe
def run_prompt(prompt: str, top_k: int = 5) -> dict:
    """Run a prompt; return top-k next-word predictions (probability and logit)."""
    m = _model()
    if not 1 <= top_k <= 50:
        raise ValueError("top_k must be between 1 and 50")
    warnings = []
    _check_prompt(m, prompt, warnings)
    with torch.no_grad():
        logits = m(prompt)[0, -1]
    return {"prompt": prompt, "top_predictions": _top_tokens(m, logits, top_k),
            "warnings": warnings}


@mcp.tool()
@safe
def ablate_head(
    prompt: str,
    layer: int,
    head: int,
    mode: str = "zero",
    target: str = "",
    compare_to: str = "",
    exact_token: bool = False,
) -> dict:
    """Switch off one attention head and compare its effect with ALL other heads.

    mode: "zero" or "mean" (mean = replace with the head's average output).
    target: word to track (e.g. " Taj"); empty = the model's top answer.
    compare_to: optional second word. If given, the tracked quantity is
        logit(target) - logit(compare_to), e.g. " Bob" vs " Alice".
    exact_token: if true, do not auto-add a leading space to target words.
    The first call for a (prompt, mode) runs 144 passes (~10-30 s on CPU);
    later calls on the same prompt are instant.
    """
    m = _model()
    L, H = m.cfg.n_layers, m.cfg.n_heads
    if not (0 <= layer < L and 0 <= head < H):
        raise ValueError(f"layer must be 0-{L - 1} and head 0-{H - 1}")
    warnings = []
    a = _analyze(m, prompt, mode, target, compare_to, exact_token, warnings)
    tid, base, abl = a["tid"], a["base"], a["abl"][layer, head]
    change = a["changes"][layer, head].item()
    out = {
        "ablated": f"L{layer}H{head}",
        "mode": mode,
        "tracked_token": _word(m, tid),
        "metric": a["metric_name"],
        "metric_before": round(a["metric_before"], 4),
        "metric_after": round(a["metric_before"] + change, 4),
        "metric_change": round(change, 4),
        "target_prob": {
            "before": round(base.softmax(-1)[tid].item(), 4),
            "after": round(a["tprob_after"][layer, head].item(), 4),
        },
        "target_logit": {
            "before": round(base[tid].item(), 3),
            "after": round(abl[tid].item(), 3),
        },
        "kl_divergence_whole_output": round(a["kl"][layer, head].item(), 4),
        "control_all_heads": _control_block(a["changes"], a["kl"], layer, head, H),
        "top_predictions_before": _top_tokens(m, base, 5),
        "top_predictions_after": _top_tokens(m, abl, 5),
        "how_to_read": (
            "Control = every other head ablated the same way on this same "
            "prompt. 'rank_by_abs_change' 1 of 144 means no other head changed "
            "the tracked quantity more. This is ONE prompt and ONE metric; it "
            "says nothing about other prompts."
        ),
        "warnings": warnings,
    }
    if a["cid"] is not None:
        out["compare_to_token"] = _word(m, a["cid"])
    return out


@mcp.tool()
@safe
def sweep_heads(
    prompt: str,
    mode: str = "zero",
    target: str = "",
    compare_to: str = "",
    top_n: int = 8,
    exact_token: bool = False,
) -> dict:
    """Ablate every head once and rank them by effect on a tracked word
    (or on logit(target) - logit(compare_to)). Also ranks by whole-output KL."""
    m = _model()
    if not 1 <= top_n <= 30:
        raise ValueError("top_n must be between 1 and 30")
    L, H = m.cfg.n_layers, m.cfg.n_heads
    warnings = []
    a = _analyze(m, prompt, mode, target, compare_to, exact_token, warnings)
    changes, kl, tprob = a["changes"].flatten(), a["kl"].flatten(), a["tprob_after"].flatten()

    def row(i):
        return {
            "head": f"L{i // H}H{i % H}",
            "metric_change": round(changes[i].item(), 4),
            "target_prob_after": round(tprob[i].item(), 4),
            "kl": round(kl[i].item(), 4),
        }

    absf = changes.abs()
    return {
        "prompt": prompt,
        "mode": mode,
        "tracked_token": _word(m, a["tid"]),
        "metric": a["metric_name"],
        "metric_before": round(a["metric_before"], 4),
        "typical_head": {
            "median_abs_change": round(absf.median().item(), 4),
            "p95_abs_change": round(torch.quantile(absf, 0.95).item(), 4),
        },
        "largest_increase": [row(i) for i in changes.topk(top_n).indices.tolist()],
        "largest_decrease": [row(i) for i in (-changes).topk(top_n).indices.tolist()],
        "largest_kl": [row(i) for i in kl.topk(top_n).indices.tolist()],
        "how_to_read": (
            "Candidates, not explanations. Zero/mean ablation of a head can be "
            "compensated by other heads, and early-layer heads can look "
            "important just because later layers depend on their output."
        ),
        "warnings": warnings,
    }


@mcp.tool()
@safe
def show_attention(prompt: str, layer: int, head: int, position: int = -1,
                   top_n: int = 6) -> dict:
    """Show which earlier tokens one head attends to from a given position
    (default: the last position, where the next word is predicted)."""
    m = _model()
    L, H = m.cfg.n_layers, m.cfg.n_heads
    if not (0 <= layer < L and 0 <= head < H):
        raise ValueError(f"layer must be 0-{L - 1} and head 0-{H - 1}")
    warnings = []
    _check_prompt(m, prompt, warnings)
    with torch.no_grad():
        _, cache = m.run_with_cache(prompt)
    pattern = cache["pattern", layer][0, head]  # [query, key]
    n = pattern.shape[0]
    if not -n <= position < n:
        raise ValueError(f"position must be between {-n} and {n - 1}")
    row = pattern[position].float().cpu()
    ids = m.tokenizer.encode(prompt)
    if len(ids) == n:
        labels = [_word(m, i) for i in ids]
    else:
        labels = [f"pos{i}" for i in range(n)]
        warnings.append("Token count mismatch; showing position numbers instead.")
    top = row.topk(min(top_n, n))
    q = position % n
    return {
        "head": f"L{layer}H{head}",
        "query_position": q,
        "query_token": labels[q],
        "attends_to": [
            {"position": i.item(), "token": labels[i.item()], "weight": round(w.item(), 3)}
            for w, i in zip(top.values, top.indices)
        ],
        "note": "Weights sum to 1. Heads often park attention on <|endoftext|> "
                "when they have nothing to do. Attention alone does not prove "
                "what a head does; pair it with ablation.",
        "warnings": warnings,
    }


@mcp.tool()
@safe
def set_mean_corpus(texts: list[str]) -> dict:
    """Choose the sentences used to compute the average head output for
    mean-ablation. Use sentences unrelated to the prompts you will test."""
    if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("texts must be a non-empty list of non-empty strings")
    if len(texts) < 5:
        raise ValueError("use at least 5 sentences for a stable average")
    STATE["corpus"] = list(texts)
    STATE["mean_z"] = None
    STATE["sweeps"] = {k: v for k, v in STATE["sweeps"].items() if k[1] != "mean"}
    return {"n_sentences": len(texts), "note": "Mean cache cleared."}


if __name__ == "__main__":
    mcp.run()