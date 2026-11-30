"""LoRA SFT of MamayLM / Gemma-3-4B on verified teacher solutions (Unsloth, T4-friendly).

  python train_sft.py --data /kaggle/input/<teacher-kernel>/ --base INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0 \
      --out /kaggle/working --hub_repo <user>/<name>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random


def load_rows(path: str, sources: set[str]) -> list[dict]:
    files = sorted(glob.glob(os.path.join(path, "**", "sft_*.jsonl"), recursive=True))
    rows = []
    for fn in files:
        with open(fn, encoding="utf-8") as f:
            rows += [r for r in map(json.loads, f) if r["source"] in sources]
    print(f"{len(rows)} examples from {len(files)} files, sources={sorted(sources)}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", default="INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0")
    ap.add_argument("--sources", default="train,synth")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--hub_repo", default="")
    args = ap.parse_args()

    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    rows = load_rows(args.data, set(args.sources.split(",")))
    random.Random(0).shuffle(rows)

    model, tokenizer = FastModel.from_pretrained(args.base, max_seq_length=2048, load_in_4bit=True,
                                                 full_finetuning=False, token=os.environ.get("HF_TOKEN"))
    model = FastModel.get_peft_model(
        model, finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True,
        r=args.rank, lora_alpha=args.rank, lora_dropout=0, bias="none", random_state=3407)
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")

    texts = [tokenizer.apply_chat_template(r["messages"], tokenize=False).removeprefix("<bos>") for r in rows]
    ds = Dataset.from_dict({"text": texts})
    trainer = SFTTrainer(
        model=model, processing_class=tokenizer, train_dataset=ds,
        args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=4, gradient_accumulation_steps=4,
                       warmup_steps=20, num_train_epochs=args.epochs, learning_rate=args.lr, logging_steps=20,
                       optim="adamw_8bit", weight_decay=0.01, lr_scheduler_type="cosine", seed=3407,
                       max_length=2048, report_to="none", output_dir=os.path.join(args.out, "ckpt"),
                       save_strategy="no"))
    trainer = train_on_responses_only(trainer, instruction_part="<start_of_turn>user\n",
                                      response_part="<start_of_turn>model\n")
    stats = trainer.train()
    print(stats, flush=True)
    with open(os.path.join(args.out, "train_log.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=1)

    lora_dir, merged_dir = os.path.join(args.out, "lora"), os.path.join(args.out, "merged")
    model.save_pretrained(lora_dir)
    tokenizer.save_pretrained(lora_dir)
    model.save_pretrained_merged(merged_dir, tokenizer)
    if args.hub_repo and os.environ.get("HF_TOKEN"):
        model.push_to_hub(args.hub_repo, token=os.environ["HF_TOKEN"], private=True)
        tokenizer.push_to_hub(args.hub_repo, token=os.environ["HF_TOKEN"], private=True)
        print("pushed adapter to", args.hub_repo)


if __name__ == "__main__":
    main()
