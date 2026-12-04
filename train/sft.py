"""LoRA fine-tuning of a base model on training chats from core.sft.render, on one GPU.

    cluster/run.sh train train/sft.py --base ibm-granite/granite-4.1-8b --data sft_clean.jsonl \
        --out $DATA_ROOT/adapters/granite-4.1-8b-clean --lr 1e-4

Each chat is tokenized with the model's chat template (core.sft.tokens), and the loss is computed only on the agent's
replies marked for training. Chats of tasks whose id hashes into --eval-share are held out to report the loss on
tasks not trained on. Writes <out>/adapter (what serve/server.py --adapter takes), <out>/log_history.json, and
provenance.json. Checkpoints go to <out>/checkpoints every --save-steps steps; rerunning the same command resumes from
the last one.
"""

import argparse
import hashlib
import json
import math
import os

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from core import provenance, store
from core.sft.tokens import IGNORE, tokenize

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def held_out(task_id: str, share: float) -> bool:
    """Whether a task is held out for the evaluation loss; the same tasks for every mix and every run."""
    return int(hashlib.sha256(task_id.encode()).hexdigest(), 16) % 10_000 < share * 10_000


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pad(batch: list[dict], pad_id: int) -> dict:
    """Pad a batch on the right: pad tokens get no attention and no loss."""
    longest = max(len(x["input_ids"]) for x in batch)
    out = {"input_ids": [], "labels": [], "attention_mask": []}
    for x in batch:
        n = longest - len(x["input_ids"])
        out["input_ids"].append(x["input_ids"] + [pad_id] * n)
        out["labels"].append(x["labels"] + [IGNORE] * n)
        out["attention_mask"].append([1] * len(x["input_ids"]) + [0] * n)
    return {k: torch.tensor(v) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="hub id of the base model")
    ap.add_argument("--data", required=True, help="JSONL file of training chats (core.sft.render)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=16, help="at most serve/server.py's --max-lora-rank (32)")
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, required=True, help="1e-4 for the 8B models, 2e-4 for the 3B models")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch", type=int, default=16, help="chats per optimizer step")
    ap.add_argument("--micro-batch", type=int, default=1, help="chats per forward pass")
    ap.add_argument("--max-length", type=int, default=9216, help="longer chats are left out and counted")
    ap.add_argument("--eval-share", type=float, default=0.05)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    train, held, too_long = [], [], 0
    for record in store.read(args.data):
        example = tokenize(tokenizer, json.loads(record["messages"]), json.loads(record["train"]))
        if len(example["input_ids"]) > args.max_length:
            too_long += 1
            continue
        (held if held_out(record["task_id"], args.eval_share) else train).append(example)
    print(
        f"{len(train)} training chats, {len(held)} held out, {too_long} longer than {args.max_length} tokens left out"
    )

    settings = {
        **vars(args),
        "data_sha256": sha256_of(args.data),
        "chats_trained": len(train),
        "chats_held_out": len(held),
        "chats_too_long": too_long,
        "tokens_learned": sum(sum(t != IGNORE for t in x["labels"]) for x in train),
        "target_modules": TARGET_MODULES,
    }
    record = provenance.start(args.out, settings)

    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.rank,
            lora_alpha=args.alpha,
            lora_dropout=args.dropout,
            target_modules=TARGET_MODULES,
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    checkpoints = os.path.join(args.out, "checkpoints")
    # warm-up over the first 3% of optimizer steps, as a step count: recent transformers versions dropped warmup_ratio
    accumulation = args.batch // args.micro_batch
    steps = math.ceil(args.epochs * math.ceil(math.ceil(len(train) / args.micro_batch) / accumulation))
    training_args = TrainingArguments(
        output_dir=checkpoints,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.micro_batch,
        per_device_eval_batch_size=args.micro_batch,
        gradient_accumulation_steps=accumulation,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=math.ceil(0.03 * steps),
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        eval_strategy="steps" if held else "no",
        eval_steps=args.save_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
    )
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=held or None,
        data_collator=lambda batch: pad(batch, pad_id),
    )
    resume = os.path.isdir(checkpoints) and any(d.startswith("checkpoint-") for d in os.listdir(checkpoints))
    trainer.train(resume_from_checkpoint=True if resume else None)
    if held:
        print(trainer.evaluate())
    model.save_pretrained(os.path.join(args.out, "adapter"))
    with open(os.path.join(args.out, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=1)
    provenance.finish(args.out, record)
    print(f"adapter in {os.path.join(args.out, 'adapter')}")


if __name__ == "__main__":
    main()
