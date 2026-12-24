from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from datasets import Dataset as HFDataset
from datasets import load_dataset
from torch.utils.data import Dataset

DATASET_NAME = "gretelai/synthetic_text_to_sql"
IGNORE_INDEX = -100

SYSTEM_PROMPT = (
    "You are an expert SQL assistant. Given a database schema and a natural "
    "language question, write the exact SQL query that answers the question. "
    "Output only the SQL query."
)


def format_user_prompt(sql_context: str, sql_prompt: str) -> str:
    """Format schema context and natural language question into a user prompt."""
    return (
        f"### Database Schema:\n{sql_context.strip()}\n\n"
        f"### Question:\n{sql_prompt.strip()}"
    )

def format_messages(example: Dict[str, Any], include_answer: bool = True) -> List[Dict[str, str]]:
    """Build chat-style messages for a gretelai/synthetic_text_to_sql record."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": format_user_prompt(
                example["sql_context"], example["sql_prompt"]
            ),
        },
    ]
    if include_answer:
        messages.append({"role": "assistant", "content": example["sql"].strip()})
        
    return messages


def format_plain_prompt(example: Dict[str, Any]) -> str:
    """Plain instruction prompt fallback for tokenizers without a chat template."""
    user_text = format_user_prompt(example["sql_context"], example["sql_prompt"])
    return f"{SYSTEM_PROMPT}\n\n{user_text}\n\n### SQL:\n"


class Text2SQLDataset(Dataset):
    """
    PyTorch Dataset for causal LM SFT on gretelai/synthetic_text_to_sql.

    Masks prompt tokens with IGNORE_INDEX (-100) in `labels` so loss is
    computed only on the target SQL query tokens.
    """

    def __init__(
        self,
        hf_dataset: HFDataset,
        tokenizer: Any,
        max_length: int = 1024,
        use_chat_template: bool = True,
    ):
        self.dataset = hf_dataset
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.use_chat_template = (
            use_chat_template and getattr(tokenizer, "chat_template", None) is not None
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def _encode_prompt(self, example: Dict[str, Any]) -> List[int]:
        if self.use_chat_template:
            messages = format_messages(example, include_answer=False)
            prompt_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            return self.tokenizer.encode(prompt_text, add_special_tokens=False)

        prompt_text = format_plain_prompt(example)
        return self.tokenizer.encode(prompt_text, add_special_tokens=True)

    def _encode_target(self, example: Dict[str, Any]) -> List[int]:
        sql_text = example["sql"].strip()
        target_ids = self.tokenizer.encode(sql_text, add_special_tokens=False)

        eos_id = self.tokenizer.eos_token_id
        if eos_id is not None and (not target_ids or target_ids[-1] != eos_id):
            target_ids = target_ids + [eos_id]
        return target_ids

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        example = self.dataset[idx]
        prompt_ids = self._encode_prompt(example)
        target_ids = self._encode_target(example)

        input_ids = (prompt_ids + target_ids)[: self.max_length]
        labels = ([IGNORE_INDEX] * len(prompt_ids) + target_ids)[: self.max_length]
        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class Text2SQLCollator:
    """Right-pads variable-length causal LM examples in a batch."""

    def __init__(self, pad_token_id: int, pad_to_multiple_of: Optional[int] = None):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        max_len = max(item["input_ids"].size(0) for item in batch)
        if self.pad_to_multiple_of:
            rem = max_len % self.pad_to_multiple_of
            if rem != 0:
                max_len += self.pad_to_multiple_of - rem

        batch_size = len(batch)
        input_ids = torch.full(
            (batch_size, max_len), self.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
        labels = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=torch.long)

        for i, item in enumerate(batch):
            seq_len = item["input_ids"].size(0)
            input_ids[i, :seq_len] = item["input_ids"]
            attention_mask[i, :seq_len] = item["attention_mask"]
            labels[i, :seq_len] = item["labels"]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def load_text2sql_datasets(
    tokenizer: Any,
    max_length: int = 1024,
    val_size: float = 0.05,
    max_train_samples: Optional[int] = None,
    max_test_samples: Optional[int] = None,
    seed: int = 42,
    use_chat_template: bool = True,
) -> Tuple[Text2SQLDataset, Optional[Text2SQLDataset], Text2SQLDataset]:
    """
    Load and wrap gretelai/synthetic_text_to_sql into train, val, and test
    Text2SQLDataset instances.
    """
    raw = load_dataset(DATASET_NAME)
    train_hf = raw["train"]
    test_hf = raw["test"]

    if max_train_samples is not None:
        train_hf = train_hf.shuffle(seed=seed).select(
            range(min(max_train_samples, len(train_hf)))
        )

    val_ds: Optional[Text2SQLDataset] = None
    if val_size > 0:
        split = train_hf.train_test_split(test_size=val_size, seed=seed)
        train_hf = split["train"]
        val_ds = Text2SQLDataset(
            split["test"],
            tokenizer=tokenizer,
            max_length=max_length,
            use_chat_template=use_chat_template,
        )

    if max_test_samples is not None:
        test_hf = test_hf.shuffle(seed=seed).select(
            range(min(max_test_samples, len(test_hf)))
        )

    train_ds = Text2SQLDataset(
        train_hf,
        tokenizer=tokenizer,
        max_length=max_length,
        use_chat_template=use_chat_template,
    )
    test_ds = Text2SQLDataset(
        test_hf,
        tokenizer=tokenizer,
        max_length=max_length,
        use_chat_template=use_chat_template,
    )
    return train_ds, val_ds, test_ds
