# Project: Catastrophic Forgetting in MoE LLMs (Mixtral + LoRA)

This project studies catastrophic forgetting in Mixture-of-Experts (MoE) large language models under sequential instruction tuning, and evaluates lightweight mitigation strategies.

We focus on a two-stage sequential learning setup:
	•	Stage A: Fine-tune on Task A (CNN/DailyMail summarization)
	•	Stage B: Fine-tune on Task B (pubmed summarization)

We evaluate forgetting on Task A during Stage B training, and investigate MoE-specific mechanisms such as router specialization drift and expert load imbalance.


## Objectives
	1.	Quantify catastrophic forgetting in Mixtral (MoE) under sequential instruction tuning.
	2.	Evaluate episodic rehearsal (replay) as a lightweight and effective mitigation.
	3.	(Optional add-on) Evaluate LoRA subspace orthogonalization as a parameter-level constraint.
	4.	Diagnose forgetting with MoE-specific routing and expert utilization metrics.


## Model & Training Setup
	•	Base model: Mixtral-8×7B (HF)
	•	Fine-tuning: QLoRA (PEFT), base model frozen
	•	Precision: bf16
	•	Optimization: AdamW
	•	Prompting: Unified instruction + short constrained outputs
	•	Output space:
	•	Prompting: Unified instruction for summarization
	•	Output space: Free-form abstractive summaries (3–5 sentences)


## Tasks

### Task A (Stage A)
	•	Dataset: CNN/DailyMail
	•	Task: News article summarization
	•	Format: Document → short abstractive summary
	•	Train size: 10k
	•	Eval size: 1.5k

### Task B (Stage B)
	•	Dataset: PubMed
	•	Task: Scientific paper summarization
	•	Format: Long document → technical abstract
	•	Train size: 10k
	•	Eval size: 1.5k


## Sequential Learning Protocol
	1.	Fine-tune Mixtral (QLoRA) on Task A → obtain checkpoint A.
	2.	Fine-tune from checkpoint A on Task B.
	3.	During Stage B, periodically evaluate on:
	•	Task A dev set (forgetting curve)
	•	Task B dev set (plasticity curve)


## Mitigation Methods

### Baseline
	•	Naive sequential fine-tuning (no mitigation)

### Episodic Rehearsal (Replay)
	•	Maintain a small memory buffer sampled from Task A training set
	•	Mix replay samples into Task B mini-batches (e.g., 10% / 20%)

### (Add-on) LoRA Subspace Constraint
	•	Penalize updates to LoRA parameters that overlap with Task-A LoRA subspace
	•	Used only as an optional extension


### Evaluation Metrics
	•	Task Performance: ROUGE-1 / ROUGE-2 / ROUGE-L
	•	Forgetting:
\text{Forgetting} = \max_t \text{ROUGE}_A(t) - \text{ROUGE}_A(\text{final})
	•	MoE Diagnostics:
	•	Expert load (token fraction per expert per layer)
	•	Router entropy / specialization
	•	Load imbalance metrics (variance / entropy)


## Expected Outputs
	•	Forgetting curves (baseline vs replay vs replay+orth)
	•	Stability–plasticity trade-off curves (replay ratio vs performance)
	•	Expert load heatmaps (before vs after sequential finetuning)
	•	Router entropy trajectories

## Training Details
	•	Model: Mixtral-8×7B (base model frozen)
	•	Fine-tuning: QLoRA adapters only (PEFT); all checkpoints store LoRA weights, not full model weights
	•	Precision: bf16 with gradient checkpointing
	•	Optimizer: AdamW
	•	Learning rate: 2e-4 (LoRA parameters only), linear warmup (3–5%), cosine decay
	•	Batching: global batch size fixed across runs; gradient accumulation used to fit GPU memory
	•	Sequence length: fixed across Stage A and Stage B to avoid confounding effects
	•	Prompting: unified summarization instruction template; identical formatting across tasks
	•	Stage A: fine-tune on Task A (CNN/DailyMail) with 10k training samples; evaluate on a fixed 1.5k held-out set (truncation: 2048)
	•	Stage B: continue fine-tuning from the Stage-A LoRA checkpoint on Task B (pubmed, 10k training samples; 1.5k eval; truncation: 2048)
	•	Replay (when enabled): mix 10% or 20% Task-A memory samples into Stage-B mini-batches (memory size: 1k–3k, stratified)
	•	Orthogonalization (add-on): applied only during Stage B as a regularization term on LoRA parameter updates; Stage A is fixed and reused across all variants
	•	Evaluation protocol: periodically evaluate on both Task A and Task B dev sets during Stage B to obtain forgetting and plasticity curves

## Add-on: LoRA Orthogonalization (Optional)

This project optionally includes a lightweight LoRA orthogonalization constraint during Stage B as an add-on analysis. This component is treated as a supplementary technique rather than the main method.
	•	Scope: applied only during Stage B; Stage-A LoRA checkpoint is fixed and reused across all variants
	•	Objective: encourage QLoRA updates for Task B to be less aligned with Task-A LoRA directions, reducing parameter-level interference between sequential tasks
	•	Implementation: an auxiliary regularization term is added to the Stage-B training objective, penalizing overlap between current LoRA updates and the Stage-A LoRA subspace (approximate, lightweight formulation)
	•	Weighting: a small coefficient (e.g., λ ∈ {0.01, 0.1}) is used; orthogonalization is combined with replay in selected runs
	•	Role in this project: orthogonalization is used as an exploratory add-on to complement data-level mitigation (replay), not as a primary contribution
	•	Experimental protocol: all add-on runs are trained from the same Stage-A LoRA checkpoint as baseline and replay runs to ensure fair comparison