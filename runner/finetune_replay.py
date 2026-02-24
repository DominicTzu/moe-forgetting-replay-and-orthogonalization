"""
sequential finetuning script to get lora weights of stage A and B.
Stage A (CNN/DM) -> Stage B (PubMed) with Mixtral + QLoRA (LoRA adapters only).

- No ROUGE eval inside training (write eval separately).
- No orth regularizer (add-on later by re-training Stage B).
- Optional replay during Stage B by mixing a CNN memory JSONL into PubMed batches.
- Saves ONLY final LoRA adapters: lora_final/

Expected JSONL line format:
{
  "id": "...",
  "task": "cnn_dm" or "pubmed",
  "source": "...",
  "target": "...",
  "prompt": "....{source}...."
}
"""

import os
import json
import random
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
)

# ============================================================
# EDIT THESE (paths + switches)
# ============================================================

SEED = 0

MODEL_NAME = "mistralai/Mixtral-8x7B-Instruct-v0.1"

# Data (train only; eval is handled by a separate script)
A_TRAIN_JSONL = "data_jsonl/cnn_dm_train10k.jsonl"
B_TRAIN_JSONL = "data_jsonl/pubmed_train10k.jsonl"

# Output directories (will create lora_final/ inside)
OUT_A_DIR = "exp/stageA_cnn"
OUT_B_DIR = "exp/stageB_pubmed_baseline"  # change per variant

# Replay (Stage B only)
ENABLE_REPLAY = True  # if True, mix in CNN memory batches during Stage B training
REPLAY_RATIO = 0.1  # 0.1 or 0.2
A_MEMORY_JSONL = "data_jsonl/cnn_dm_memory2k.jsonl"  # only used if ENABLE_REPLAY=True

# Token lengths (keep SAME for both stages to avoid confounds)
MAX_SOURCE_TOKENS = 2048
MAX_TARGET_TOKENS = 256

# Training hyperparams
PER_DEVICE_TRAIN_BSZ = 1
GRAD_ACCUM_STEPS = 16
LR = 2e-4
WARMUP_RATIO = 0.05
LR_SCHEDULER = "cosine"
OPTIM = "paged_adamw_8bit"
BF16 = True
GRADIENT_CHECKPOINTING = True
LOGGING_STEPS = 20
NUM_WORKERS = 2
EPOCHS_A = 1.0
EPOCHS_B = 1.0

# LoRA / QLoRA
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]  # stable default
# to debug
DEBUG_N = 100  # set to None or 0 to disable debug mode (use full dataset)

# -----------------------------
# Dataset / Collator
# -----------------------------
class JsonlSummDataset(Dataset):
    def __init__(self, path: str):
        self.rows: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))
        # ---- DEBUG: take first N samples ----
        if "DEBUG_N" in globals() and DEBUG_N and DEBUG_N > 0: # globals函数获取全局变量
            self.rows = self.rows[:DEBUG_N]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.rows[idx]


class CausalSummCollator:
    """
    Causal LM summarization:
    input = prompt(source) + target + eos
    labels mask prompt tokens (-100) so loss is only on target tokens.
    """

    def __init__(self, tokenizer, max_source_tokens: int, max_target_tokens: int):
        self.tok = tokenizer
        self.max_source_tokens = max_source_tokens
        self.max_target_tokens = max_target_tokens

    def _build_one(self, ex: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        prompt_tmpl = ex["prompt"]
        source = ex["source"]
        target = ex["target"]

        prompt = prompt_tmpl.format(source=source)

        prompt_ids = self.tok(
            prompt,
            truncation=True,
            max_length=self.max_source_tokens,
            add_special_tokens=True,
        )["input_ids"]

        tgt_text = target
        if self.tok.eos_token is not None:
            tgt_text = target + self.tok.eos_token

        target_ids = self.tok(
            tgt_text,
            truncation=True,
            max_length=self.max_target_tokens,
            add_special_tokens=False,
        )["input_ids"]

        input_ids = prompt_ids + target_ids
        labels = [-100] * len(prompt_ids) + target_ids

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        built = [self._build_one(ex) for ex in batch]

        input_ids = [x["input_ids"] for x in built]
        labels = [x["labels"] for x in built]

        input_ids_padded = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tok.pad_token_id
        )
        labels_padded = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=-100
        )

        attention_mask = (input_ids_padded != self.tok.pad_token_id).long()
        return {
            "input_ids": input_ids_padded,
            "labels": labels_padded,
            "attention_mask": attention_mask,
        }


class MixedBatchLoader:
    """
    Yield batches from main_loader and mem_loader with probability mem_ratio.
    Memory loader is cycled; epoch length is defined by main_loader.
    """

    def __init__(self, main_loader: DataLoader, mem_loader: DataLoader, mem_ratio: float, seed: int):
        self.main_loader = main_loader
        self.mem_loader = mem_loader
        self.mem_ratio = float(mem_ratio)
        self.rng = random.Random(seed) # create a separate RNG for reproducibility
        self.dataset = main_loader.dataset  # for Trainer compatibility

    def __iter__(self):
        main_it = iter(self.main_loader)
        mem_it = iter(self.mem_loader)

        while True:
            try:
                use_mem = self.rng.random() < self.mem_ratio # decide whether to yield from memory or main loader
                if use_mem:
                    try:
                        yield next(mem_it)
                    except StopIteration:
                        mem_it = iter(self.mem_loader)
                        yield next(mem_it)
                else:
                    yield next(main_it)
            except StopIteration:
                break

    def __len__(self):
        return len(self.main_loader)


# -----------------------------
# Model build (QLoRA)
# -----------------------------
def build_qlora(model_name: str):
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=GRADIENT_CHECKPOINTING)

    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model, tok


def save_final_adapter(trainer: Trainer, tokenizer, out_dir: str):
    final_dir = os.path.join(out_dir, "lora_final")
    os.makedirs(final_dir, exist_ok=True)
    trainer.model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)


# -----------------------------
# Stage A / Stage B
# -----------------------------
def train_stage_A():
    os.makedirs(OUT_A_DIR, exist_ok=True)

    train_ds = JsonlSummDataset(A_TRAIN_JSONL)
    model, tok = build_qlora(MODEL_NAME)
    collator = CausalSummCollator(tok, MAX_SOURCE_TOKENS, MAX_TARGET_TOKENS)

    args = TrainingArguments(
        output_dir=OUT_A_DIR,
        overwrite_output_dir=True,
        seed=SEED,
        bf16=BF16,
        gradient_checkpointing=GRADIENT_CHECKPOINTING,
        optim=OPTIM,
        learning_rate=LR,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type=LR_SCHEDULER,
        num_train_epochs=EPOCHS_A,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BSZ,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        logging_steps=LOGGING_STEPS,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=NUM_WORKERS,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        data_collator=collator,
    )

    trainer.train()
    save_final_adapter(trainer, tok, OUT_A_DIR)


def train_stage_B():
    os.makedirs(OUT_B_DIR, exist_ok=True)

    train_ds = JsonlSummDataset(B_TRAIN_JSONL)

    base_model, tok = build_qlora(MODEL_NAME)
    stageA_adapter_path = os.path.join(OUT_A_DIR, "lora_final")
    model = PeftModel.from_pretrained(base_model, stageA_adapter_path, is_trainable=True)

    collator = CausalSummCollator(tok, MAX_SOURCE_TOKENS, MAX_TARGET_TOKENS)

    args = TrainingArguments(
        output_dir=OUT_B_DIR,
        overwrite_output_dir=True,
        seed=SEED,
        bf16=BF16,
        gradient_checkpointing=GRADIENT_CHECKPOINTING,
        optim=OPTIM,
        learning_rate=LR,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type=LR_SCHEDULER,
        num_train_epochs=EPOCHS_B,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BSZ,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        logging_steps=LOGGING_STEPS,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=NUM_WORKERS,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        data_collator=collator,
    )

    # Optional replay: mix CNN memory into PubMed batches
    if ENABLE_REPLAY:
        mem_ds = JsonlSummDataset(A_MEMORY_JSONL)

        def get_mixed_train_dataloader():
            main_loader = DataLoader(
                train_ds,
                batch_size=PER_DEVICE_TRAIN_BSZ,
                shuffle=True,
                collate_fn=collator,
                num_workers=NUM_WORKERS,
                pin_memory=True,
            )
            mem_loader = DataLoader(
                mem_ds,
                batch_size=PER_DEVICE_TRAIN_BSZ,
                shuffle=True,
                collate_fn=collator,
                num_workers=NUM_WORKERS,
                pin_memory=True,
            )
            return MixedBatchLoader(main_loader, mem_loader, REPLAY_RATIO, seed=SEED)

        trainer.get_train_dataloader = get_mixed_train_dataloader  # type: ignore

    trainer.train()
    save_final_adapter(trainer, tok, OUT_B_DIR)


def main():
    set_seed(SEED)

    # Stage A
    train_stage_A()

    # Stage B (baseline or replay)
    train_stage_B()

    print("Done.")
    print("Stage A adapter:", os.path.join(OUT_A_DIR, "lora_final"))
    print("Stage B adapter:", os.path.join(OUT_B_DIR, "lora_final"))


if __name__ == "__main__":
    main()

"""
tmux里跑防止断线
tmux new -s ft
python finetune_replay.py 2>&1 | tee -a exp_cf/logs/console.log
"""