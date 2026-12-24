import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from tqdm.auto import tqdm

from dataset import IGNORE_INDEX, Text2SQLCollator, load_text2sql_datasets
from lora import inject_lora, save_lora

# Hyperparameters
MODEL_NAME = "Qwen/Qwen3-0.6B-Base"  # or Qwen/Qwen3-0.6B-Base / Qwen/Qwen3-4B-Base
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
R, ALPHA, DROPOUT = 8, 16.0, 0.05

MAX_LENGTH = 512
MAX_TRAIN_SAMPLES = 10000  # None for full ~100k dataset
EPOCHS = 2
BATCH_SIZE = 4
GRAD_ACCUM = 4
LR = 2e-4
OUTPUT_PATH = "checkpoints/lora.pt"


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    use_amp = device.type == "cuda"

    # 1. Data (plain prompt since Qwen3-Base is not chat-tuned)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds, val_ds, _ = load_text2sql_datasets(
        tokenizer,
        max_length=MAX_LENGTH,
        val_size=0.02,
        max_train_samples=MAX_TRAIN_SAMPLES,
        use_chat_template=False,
    )
    collator = Text2SQLCollator(pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collator)

    # 2. Model + LoRA
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=dtype).to(device)
    model.config.use_cache = False
    inject_lora(model, TARGET_MODULES, r=R, alpha=ALPHA, dropout_rate=DROPOUT)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    total_steps = (len(train_loader) // GRAD_ACCUM) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.05 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dtype == torch.float16)

    # 3. Train loop
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, EPOCHS + 1):
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
        for step, batch in enumerate(pbar, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            if (batch["labels"] != IGNORE_INDEX).sum() == 0:
                continue

            with torch.amp.autocast(device.type, dtype=dtype, enabled=use_amp):
                loss = model(**batch).loss / GRAD_ACCUM

            scaler.scale(loss).backward()

            if step % GRAD_ACCUM == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                pbar.set_postfix(loss=f"{loss.item() * GRAD_ACCUM:.4f}")

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast(device.type, dtype=dtype, enabled=use_amp):
                    val_loss += model(**batch).loss.item()
        print(f"Epoch {epoch} | val_loss: {val_loss / len(val_loader):.4f}")
        model.train()

    save_lora(model, OUTPUT_PATH)
    print(f"Saved LoRA weights to {OUTPUT_PATH}")


if __name__ == "__main__":
    train()
