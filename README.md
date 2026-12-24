# Text2SQL

Fine-tuning **Qwen3-Base** on [`gretelai/synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) using a custom, dependency-free PyTorch implementation of **LoRA (Low-Rank Adaptation)** — no `peft` library — paired with an interactive Gradio + SQLite demo.

## Highlights

![LoRA Architecture](assets/lora_architecture.svg)

- **From-scratch LoRA (`lora.py`)**:
  - `LoRALinear` wraps frozen `nn.Linear` layers with trainable `float32` low-rank matrices $A \in \mathbb{R}^{r \times k}$ (Gaussian init, $\sigma = 1/\sqrt{k}$) and $B \in \mathbb{R}^{d \times r}$ (zero init, so the wrapped layer is an exact identity at step 0), computing $h = W_0 x + \frac{\alpha}{r} B A\,\text{dropout}(x)$.
  - Mixed-precision safe: adapter weights stay in `fp32` while base weights run in `bf16`/`fp16`, casting the delta back to `base_out.dtype`.
  - `inject_lora()` recursively replaces target `nn.Linear` projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and freezes all base weights.
  - `save_lora()` / `load_lora()` persist only adapter weights and config (a few MB instead of full model checkpoints) with strict key validation.
  - `merge_lora()` folds $\frac{\alpha}{r} B A$ into `base_layer.weight` in-place and unwraps `LoRALinear` back to plain `nn.Linear` for zero inference overhead.
- **Supervised Fine-Tuning Pipeline (`dataset.py`, `train.py`)**:
  - Formats schema (`sql_context`) + question (`sql_prompt`) → target SQL (`sql`), masking prompt tokens with `-100` so cross-entropy loss is computed strictly on SQL output tokens.
  - Supports mixed precision (`bf16` on L4/A100, `fp16` + `GradScaler` on T4), gradient checkpointing with `enable_input_require_grads()`, gradient accumulation, and cosine LR warmup.
- **Interactive Demo (`app.py`)**:
  - Gradio web app where users select a sample database, enter a natural language question, generate SQL with the fine-tuned model, and execute the query live against an ephemeral, read-only in-memory SQLite database.

## Project Structure

```text
.
├── lora.py                  # From-scratch LoRA module + inject/save/load/merge utilities
├── dataset.py               # Dataset formatting, prompt-masked tokenization, and collator
├── train.py                 # Fine-tuning script (Colab / local GPU)
├── app.py                   # Gradio + in-memory SQLite demo web app
└── unit_tests/
    └── test_lora.py         # Unit tests for LoRALinear and adapter utilities
```

## Setup

```bash
pip install torch transformers datasets tqdm gradio
```

## Running Unit Tests

```bash
python -m unittest unit_tests/test_lora.py
# or
pytest unit_tests/test_lora.py
```

## Training

Edit the hyperparameters at the top of `train.py` (default: `Qwen/Qwen3-0.6B-Base`, `r=8`, `alpha=16.0`, 10k sampled rows) and run:

```bash
python train.py
```

### Google Colab

1. Set runtime to **GPU** (T4, L4, or A100).
2. Clone the repo and install dependencies (`transformers`, `datasets`, `tqdm`).
3. Run `!python train.py` and copy `checkpoints/lora.pt` to Google Drive.

## Results

Fine-tuned `Qwen/Qwen3-0.6B-Base` with LoRA (`r=8`, `alpha=16.0`, `dropout=0.05` on `q_proj`, `k_proj`, `v_proj`, `o_proj`) on 10,000 shuffled samples from `gretelai/synthetic_text_to_sql` (9,800 train / 200 val, effective batch size 16, `lr=2e-4`, `max_length=512`) on Google Colab Pro:

| Epoch | Train Loss | Validation Loss | Wall Time |
| :---: | :---: | :---: | :---: |
| 1 | 0.1326 | 0.2480 | 14m 58s |
| 2 | 0.1172 | 0.2330 | 14m 53s |

Validation loss decreased cleanly across both epochs (~30 minutes total) without overfitting.

## Running the Demo

```bash
python app.py
# Or with a custom checkpoint / public Colab share link:
LORA_PATH=checkpoints/lora.pt GRADIO_SHARE=1 python app.py
```

## Development & AI Assistance Note

The core LoRA implementation in `lora.py` — including the low-rank forward math, mixed-precision handling, parameter freezing, injection, serialization, and weight merging — was written directly by the author.

AI coding tools were used to accelerate boilerplate and scaffolding in `dataset.py`, `train.py`, `app.py`, and test case expansion in `unit_tests/test_lora.py`. All generated code was reviewed, verified, and adapted by the author with a full working understanding of the data pipeline, loss masking, mixed-precision training loop, and inference setup.

## References

- Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).

<!-- ```bibtex
@inproceedings{hu2022lora,
  title     = {LoRA: Low-Rank Adaptation of Large Language Models},
  author    = {Hu, Edward J. and Shen, Yelong and Wallis, Phillip and Allen-Zhu, Zeyuan and Li, Yuanzhi and Wang, Shean and Wang, Lu and Chen, Weizhu},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2022},
  url       = {https://arxiv.org/abs/2106.09685}
}
``` -->
