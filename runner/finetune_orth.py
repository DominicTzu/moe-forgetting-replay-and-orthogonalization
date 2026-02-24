"""
finetune_orth.py 

Stage B finetune with an orthogonalization-style add-on

What it does:
- Loads base Mixtral in 4-bit (QLoRA setup)
- Loads Stage-A LoRA adapter as the starting point (this is checkpoint_A)
- Continues training on Task B (PubMed train10k)
- Adds a lightweight "orth" penalty on LoRA parameter updates relative to Stage-A LoRA:
    delta = (current_lora_params - loraA_params)
    penalty = ( <delta, vA> )^2   where vA is normalized Stage-A LoRA parameter vector
  (This discourages Stage-B updates from moving in the same direction as Stage-A LoRA.)

- Optional replay: mix CNN memory batches into PubMed training batches.

Saves:
- OUT_B_DIR/lora_final/   (LoRA adapter only)

Input JSONL (one per line):
{
  "id": "...",
  "task": "...",
  "source": "...",
  "target": "...",
  "prompt": "....{source}...."
}
"""

import os
import json
import random
from typing import Any, Dict, List, Optional, Tuple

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

# Stage A adapter (must exist)
STAGEA_LORA_DIR = "exp/stageA_cnn/lora_final"

# Stage B data
B_TRAIN_JSONL = "data_jsonl/pubmed_train10k.jsonl"

# Output (change per variant)
OUT_B_DIR = "exp/stageB_pubmed_replay10_orth"

# Replay (optional)
ENABLE_REPLAY = True
REPLAY_RATIO = 0.1
A_MEMORY_JSONL = "data_jsonl/cnn_dm_memory2k.jsonl"

# Token lengths (keep consistent with your main runs)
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
EPOCHS_B = 1.0

# QLoRA / LoRA
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

# Orth add-on strength
ORTH_LAMBDA = 0.1   # try 0.01 / 0.1

# Numerical stability
ORTH_EPS = 1e-12

# to debug
DEBUG_N = 100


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
        self.rng = random.Random(seed)
        self.dataset = main_loader.dataset  # for Trainer compatibility

    def __iter__(self):
        main_it = iter(self.main_loader)
        mem_it = iter(self.mem_loader)

        while True:
            try:
                use_mem = self.rng.random() < self.mem_ratio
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
# Model build (QLoRA) + load Stage A adapter
# -----------------------------
def build_base_qlora(model_name: str) -> Tuple[torch.nn.Module, Any]:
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


def load_stageA_as_start(model, stageA_dir: str):
    # Load Stage-A adapter weights into the current LoRA-structured model (trainable)
    return PeftModel.from_pretrained(model, stageA_dir, is_trainable=True)


def save_final_adapter(trainer: Trainer, tokenizer, out_dir: str):
    final_dir = os.path.join(out_dir, "lora_final")
    os.makedirs(final_dir, exist_ok=True)
    trainer.model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)


# -----------------------------
# Orth penalty (lightweight)
# -----------------------------
def collect_lora_params(model) -> List[Tuple[str, torch.nn.Parameter]]:
    """
    Return a stable-ordered list of (name, param) for trainable LoRA params.
    """
    out = []
    for name, p in model.named_parameters():
        if p.requires_grad and ("lora_" in name):
            out.append((name, p))
    out.sort(key=lambda x: x[0])
    return out


@torch.no_grad()
def snapshot_lora_params(model) -> Dict[str, torch.Tensor]:
    """
    Snapshot current LoRA params (detached clone) for later delta computation.
    """
    snap: Dict[str, torch.Tensor] = {}
    for name, p in collect_lora_params(model):
        snap[name] = p.detach().clone()
    return snap


@torch.no_grad()
def build_vA_unit_from_snapshot(model, snapA: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    """
    Build a single normalized vector vA from Stage-A LoRA parameters (snapA),
    concatenated in name-sorted order to match collect_lora_params().
    """
    chunks = []
    for name, _p in collect_lora_params(model):
        t = snapA[name].to(device=device)
        chunks.append(t.reshape(-1))
    vA = torch.cat(chunks, dim=0)
    vA = vA / (vA.norm() + ORTH_EPS)
    return vA


def orth_penalty_delta_proj(model, snapA: Dict[str, torch.Tensor], vA_unit: torch.Tensor) -> torch.Tensor:
    """
    Compute penalty = (<delta, vA_unit>)^2
    where delta = current_lora_params - snapA (Stage-A snapshot).
    """
    chunks = []
    device = vA_unit.device
    for name, p in collect_lora_params(model):
        a = snapA[name].to(device=device)
        chunks.append((p - a).reshape(-1))
    delta = torch.cat(chunks, dim=0)
    proj = torch.dot(delta, vA_unit)
    return proj * proj


class OrthTrainer(Trainer):
    def __init__(self, orth_lambda: float, snapA: Dict[str, torch.Tensor], vA_unit: torch.Tensor, **kwargs):
        super().__init__(**kwargs)
        self.orth_lambda = float(orth_lambda)
        self.snapA = snapA
        self.vA_unit = vA_unit

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        loss = outputs.loss

        if self.orth_lambda > 0:
            pen = orth_penalty_delta_proj(model, self.snapA, self.vA_unit)
            loss = loss + (self.orth_lambda * pen)

        return (loss, outputs) if return_outputs else loss


# -----------------------------
# Main: Stage B with orth add-on
# -----------------------------
def main():
    set_seed(SEED)
    os.makedirs(OUT_B_DIR, exist_ok=True)

    # Data
    train_ds = JsonlSummDataset(B_TRAIN_JSONL)

    # Build model + load Stage A adapter
    base_model, tok = build_base_qlora(MODEL_NAME)
    model = load_stageA_as_start(base_model, STAGEA_LORA_DIR)

    # Snapshot Stage-A LoRA params (reference), and build vA_unit on the training device
    # Note: the model is sharded across devices ("auto"), but LoRA params live on the same devices
    # as their modules. For the penalty we need a single device tensor; easiest is to pick the
    # device of the first LoRA param and move snapshots there.
    lora_list = collect_lora_params(model)
    if len(lora_list) == 0:
        raise RuntimeError("No trainable LoRA params found. Check your LoRA config / target_modules.")

    ref_device = lora_list[0][1].device
    snapA = snapshot_lora_params(model)
    vA_unit = build_vA_unit_from_snapshot(model, snapA, device=ref_device)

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

    trainer = OrthTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        data_collator=collator,
        orth_lambda=ORTH_LAMBDA,
        snapA=snapA,
        vA_unit=vA_unit,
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

    print("Done.")
    print("Stage A adapter:", STAGEA_LORA_DIR)
    print("Stage B (orth) adapter:", os.path.join(OUT_B_DIR, "lora_final"))
    print("Replay:", ENABLE_REPLAY, "ratio=", REPLAY_RATIO if ENABLE_REPLAY else 0.0)
    print("ORTH_LAMBDA:", ORTH_LAMBDA)


if __name__ == "__main__":
    main()

"""
tmux里跑防止断线
tmux new -s ft
python finetune_orth.py 2>&1 | tee -a exp_cf/logs/console.log
"""