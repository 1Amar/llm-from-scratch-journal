# LLM Books Workspace

Learning LLMs by implementing, using two books:

- **Raschka, *Build a Large Language Model (From Scratch)***: the main track. You build a GPT yourself.
- **Alammar & Grootendorst, *Hands-On Large Language Models***: the applied track. You use real models and libraries.

> Code in `raschka/` and `alammar/` is my own re-implementation while working through the books. The original code is © Sebastian Raschka (2024, [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)) and Jay Alammar & Maarten Grootendorst (2024, [Hands-On-Large-Language-Models](https://github.com/HandsOnLLM/Hands-On-Large-Language-Models)), both Apache 2.0. Experiments, `rebuild/` and `projects/` are my own work.

**Rule:** Raschka sets the pace. Alammar chapters slot in next to the Raschka chapter they connect to.

## Folder layout

```
raschka/chXX/     your own typed code for each chapter (notebook or .py) + notes.md
alammar/chXX/     same, for Alammar
karpathy/         optional Karpathy videos (see "Karpathy" below)
rebuild/          rewrite key pieces FROM MEMORY after each chapter (no peeking)
projects/         portfolio projects that go beyond the books
reference/        official book repos (read-only; do not edit, not committed)
data/             datasets and downloaded weights (not committed)
```

## Schedule (about 10–12 weeks)

| Week | Raschka (build) | Alammar (apply) | Karpathy (optional) |
|---|---|---|---|
| 0 | Appendix A: PyTorch | Ch 1 | Video 1: micrograd |
| 1–2 | Ch 2: tokenization, data loaders | Ch 2: tokens and embeddings | Video 8: GPT tokenizer |
| 3–4 | Ch 3: attention | Ch 3: inside LLMs | |
| 5 | Ch 4: GPT model | Ch 4–5: classification, clustering | Video 7: build GPT (second pass) |
| 6–7 | Ch 5: pretraining, GPT-2 weights | Ch 6–7: prompting, agents | |
| 8 | Ch 6: classification fine-tune | Ch 8: semantic search and RAG | |
| 9–10 | Ch 7: instruction fine-tune + Appendix E: LoRA | Ch 10–12: embeddings, SFT, QLoRA, DPO | |
| 11 | Bonus folders (below) | Ch 9: multimodal | Video 9: reproduce GPT-2 |

## Steps for each chapter

1. Read the section, then **type** the code into `raschka/chXX/`. Never copy and paste.
2. Before running a cell, write the expected shape or output as a comment, e.g. `# expect (2, 6, 768)`.
3. Break one thing on purpose (remove the mask or the scaling) and note what happens.
4. Close the book and rewrite the core piece in `rebuild/`.
5. Fill in `notes.md`, then tick the chapter off in `PROGRESS.md`.

## Raschka bonus material worth doing (in `reference/raschka-LLMs-from-scratch`)

- `ch02/05_bpe-from-scratch`: BPE implemented yourself
- `ch03/02_bonus_efficient-multihead-attention`
- `ch04/03_kv-cache`, `ch04/04_gqa`: what modern models do
- `ch05/02_alternative_weight_loading`: load GPT-2 **without TensorFlow** (use this on Windows)
- `ch05/07_gpt_to_llama`, `ch05/11_qwen3`: turn your GPT into Llama or Qwen
- `ch05/04_learning_rate_schedulers`

## Hardware: GTX 1080, 8 GB, Pascal sm_61

- Train in **FP32**. Pascal has no BF16, and its FP16 math is very slow. Remove any `bfloat16` or `autocast` lines.
- Everything in Raschka runs locally (GPT-2 124M and 355M).
- For Alammar Ch 7 (llama-cpp), Ch 9, and Ch 12 (QLoRA, bitsandbytes), use **Google Colab or Kaggle** (free T4 GPU).

## Karpathy

Optional, not a third curriculum. Only the videos listed in the schedule. They're best watched **after** the matching Raschka chapter, as a second explanation of the same idea.

## Environment

```bash
.venv/Scripts/python.exe setup_check.py     # verify
.venv/Scripts/jupyter lab                   # pick the "Python (llm-books)" kernel
```
