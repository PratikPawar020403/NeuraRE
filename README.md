# NeuraRE (`neura-rea` MCP Server)

An MCP (Model Context Protocol) server for interactive mechanistic interpretability on small language models (default: `gpt2`) using TransformerLens.

## Tools (v0.2)
- `load_model`: Load a model into memory (`gpt2` by default).
- `tokenize`: Inspect how text is split into tokens.
- `run_prompt`: Get top-k next-token predictions with probabilities and raw logits.
- `ablate_head`: Ablate a single attention head (`zero` or `mean` mode) and compare against all other heads.
- `sweep_heads`: Ablate every head once and rank by effect on a target token (or `logit(target) - logit(compare_to)`) and whole-output KL.
- `show_attention`: Inspect top attended tokens for a head at a given position.
- `set_mean_corpus`: Configure the sentences used for `mean`-ablation.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Antigravity MCP Config

Add to `mcp_config.json`:

```json
{
  "mcpServers": {
    "neura-rea": {
      "command": "C:/path/to/neura-rea/.venv/Scripts/python.exe",
      "args": ["C:/path/to/neura-rea/server.py"]
    }
  }
}
```
