"""ضبط دقيق QLoRA (4-bit) لنموذج لغوي مفتوح المصدر عبر Transformers + PEFT.

* القراءة من ``data/finetune/train.jsonl`` (و``val.jsonl`` إن وُجد) مع تحقق صارم.
* كوانتيز 4-bit (nf4) + LoRA (r, alpha, dropout, target_modules من config.yaml).
* تعطيل حساب الخسارة على رموز الحشو (labels = -100) وتقييم أثناء التدريب.

التشغيل:
    python -m src.training.train_qlora --config config.yaml --dry-run   # فحص بدون GPU
    python -m src.training.train_qlora --config config.yaml             # يحتاج GPU
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.config_loader import cfg_get, load_config, resolve_path, setup_logging
from src.training.dataset_builder import validate_record_errors

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = (
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n{output}"
)


def format_record(example: Dict[str, Any]) -> Dict[str, str]:
    """يحوّل سجل JSONL إلى نص تدريب واحد بصيغة Instruction/Input/Response."""
    return {
        "text": PROMPT_TEMPLATE.format(
            instruction=str(example.get("instruction", "")).strip(),
            input=str(example.get("input", "")).strip(),
            output=str(example.get("output", "")).strip(),
        )
    }


def load_jsonl(path: Path, label: str) -> List[Dict[str, Any]]:
    """يقرأ ملف JSONL ويتحقق من كل سجل قبل التدريب."""
    if not path.exists():
        raise FileNotFoundError(f"ملف {label} غير موجود: {path}")
    records: List[Dict[str, Any]] = []
    invalid = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("سطر %d في %s ليس JSON صالحاً: %s", line_number, path.name, exc)
                invalid += 1
                continue
            problems = validate_record_errors(record)
            if problems:
                logger.warning("سطر %d مرفوض: %s", line_number, "; ".join(problems))
                invalid += 1
                continue
            records.append(record)
    if not records:
        raise ValueError(f"لا يوجد أي سجل صالح في {path}")
    if invalid:
        logger.warning("تم تخطي %d سجلاً غير صالح في %s", invalid, path.name)
    return records


def _try_load_jsonl(path: Path, label: str) -> List[Dict[str, Any]]:
    """يقرأ JSONL إن وُجد وكان يحتوي سجلات صالحة، وإلا يرجع قائمة فارغة."""
    if not path.exists():
        return []
    try:
        return load_jsonl(path, label)
    except ValueError as exc:
        logger.warning("تجاهل ملف %s: %s", path, exc)
        return []


def plan_training(config_path: str | Path | None = None) -> Dict[str, Any]:
    """ملخص خطة التدريب + فحص الملفات، بدون تحميل أي نموذج أو GPU."""
    cfg = load_config(config_path)
    training_cfg = cfg.get("training", {})
    train_path = resolve_path(cfg_get(cfg, "paths.train_jsonl", "data/finetune/train.jsonl"))
    val_path = resolve_path(cfg_get(cfg, "paths.val_jsonl", "data/finetune/val.jsonl"))
    out_dir = resolve_path(cfg_get(cfg, "paths.lora_output_dir", "artifacts/qlora_adapter"))

    train_records = _try_load_jsonl(train_path, "التدريب")
    val_records = _try_load_jsonl(val_path, "التحقق")

    plan = {
        "base_model": training_cfg.get("base_model"),
        "load_in_4bit": bool(training_cfg.get("load_in_4bit", True)),
        "quant_type": training_cfg.get("bnb_4bit_quant_type", "nf4"),
        "lora_r": int(training_cfg.get("lora_r", 16)),
        "lora_alpha": int(training_cfg.get("lora_alpha", 32)),
        "lora_dropout": float(training_cfg.get("lora_dropout", 0.05)),
        "learning_rate": float(training_cfg.get("learning_rate", 2e-4)),
        "num_train_epochs": float(training_cfg.get("num_train_epochs", 3)),
        "gradient_accumulation_steps": int(training_cfg.get("gradient_accumulation_steps", 8)),
        "per_device_train_batch_size": int(training_cfg.get("per_device_train_batch_size", 1)),
        "max_seq_length": int(training_cfg.get("max_seq_length", 2048)),
        "train_records": len(train_records),
        "val_records": len(val_records),
        "train_jsonl": str(train_path),
        "val_jsonl": str(val_path),
        "output_dir": str(out_dir),
        "train_jsonl_exists": train_path.exists(),
        "val_jsonl_exists": val_path.exists(),
    }
    if not train_records:
        plan["warning"] = "ملف التدريب غير موجود أو فارغ: شغّل src.training.dataset_builder أولاً."
    return plan


def train_qlora(
    config_path: str | Path | None = None,
    dry_run: bool = False,
    max_steps: int = -1,
) -> Dict[str, Any]:
    """ينفّذ الضبط الدقيق. ``dry_run=True`` يفحص كل شيء بدون تحميل النموذج."""
    cfg = load_config(config_path)
    setup_logging(cfg_get(cfg, "project.log_level", "INFO"))
    plan = plan_training(config_path)

    if dry_run:
        logger.info("وضع الفحص (dry-run): %s", json.dumps(plan, ensure_ascii=False))
        return plan

    if plan.get("warning"):
        raise FileNotFoundError(plan["warning"])

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise ImportError(
            "متطلبات التدريب غير مثبتة (torch/transformers/peft/datasets). "
            "نفّذ: pip install -r requirements.txt"
        ) from exc

    training_cfg = cfg.get("training", {})
    use_4bit = bool(training_cfg.get("load_in_4bit", True))
    if use_4bit and not torch.cuda.is_available():
        raise RuntimeError(
            "التدريب بكوانتيز 4-bit يحتاج GPU مع CUDA (bitsandbytes). "
            "استخدم --dry-run للتحقق من البيانات والإعدادات بدون GPU، "
            "أو شغّل التدريب على جهاز به GPU."
        )

    dtype_name = str(training_cfg.get("bnb_4bit_compute_dtype", "bfloat16"))
    compute_dtype = getattr(torch, dtype_name, torch.bfloat16)

    quantization_config = None
    if use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=str(training_cfg.get("bnb_4bit_quant_type", "nf4")),
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    base_model = str(training_cfg.get("base_model", "Qwen/Qwen2.5-7B-Instruct"))
    logger.info("تحميل النموذج الأساسي: %s", base_model)
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=compute_dtype if quantization_config else "auto",
    )
    if quantization_config is not None:
        model = prepare_model_for_kbit_training(model)
    if bool(training_cfg.get("gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=int(training_cfg.get("lora_r", 16)),
        lora_alpha=int(training_cfg.get("lora_alpha", 32)),
        lora_dropout=float(training_cfg.get("lora_dropout", 0.05)),
        target_modules=list(training_cfg.get("target_modules", [])),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_path = Path(plan["train_jsonl"])
    val_path = Path(plan["val_jsonl"])
    raw_train = load_dataset("json", data_files=str(train_path), split="train")
    datasets_map: Dict[str, Any] = {"train": raw_train}
    if val_path.exists() and plan["val_records"]:
        datasets_map["validation"] = load_dataset(
            "json", data_files=str(val_path), split="train"
        )

    max_length = int(training_cfg.get("max_seq_length", 2048))

    def tokenize_batch(batch: Dict[str, List[str]]) -> Dict[str, Any]:
        texts = [format_record({"instruction": i, "input": inp, "output": out})["text"]
                 for i, inp, out in zip(batch["instruction"], batch["input"], batch["output"])]
        return tokenizer(texts, truncation=True, max_length=max_length)

    tokenized = {
        split: dataset.map(
            tokenize_batch,
            batched=True,
            remove_columns=dataset.column_names,
            desc=f"tokenize-{split}",
        )
        for split, dataset in datasets_map.items()
    }

    out_dir = Path(plan["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    bf16_supported = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    training_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=int(training_cfg.get("per_device_train_batch_size", 1)),
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=int(training_cfg.get("gradient_accumulation_steps", 8)),
        learning_rate=float(training_cfg.get("learning_rate", 2e-4)),
        num_train_epochs=float(training_cfg.get("num_train_epochs", 3)),
        warmup_ratio=float(training_cfg.get("warmup_ratio", 0.05)),
        logging_steps=int(training_cfg.get("logging_steps", 5)),
        save_steps=int(training_cfg.get("save_steps", 50)),
        eval_steps=int(training_cfg.get("eval_steps", 50)),
        save_total_limit=int(training_cfg.get("save_total_limit", 2)),
        eval_strategy="steps" if "validation" in tokenized else "no",
        bf16=bf16_supported,
        fp16=bool(torch.cuda.is_available() and not bf16_supported),
        gradient_checkpointing=bool(training_cfg.get("gradient_checkpointing", True)),
        seed=int(training_cfg.get("seed", 42)),
        data_seed=int(training_cfg.get("seed", 42)),
        report_to="none",
        max_steps=max_steps,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized.get("validation"),
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    trainer.train()
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    metrics = trainer.evaluate() if "validation" in tokenized else {}
    if metrics:
        (out_dir / "eval_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    logger.info("اكتمل التدريب وحُفظ المحوّل في: %s", out_dir)

    result = dict(plan)
    result.update({"trained": True, "metrics": metrics})
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="تدريب QLoRA على بيانات المشروع.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--dry-run", action="store_true", help="فحص البيانات والإعدادات فقط")
    parser.add_argument("--max-steps", type=int, default=-1, help="حد أقصى لخطوات التدريب")
    args = parser.parse_args(argv)

    result = train_qlora(config_path=args.config, dry_run=args.dry_run, max_steps=args.max_steps)
    print(json.dumps({k: v for k, v in result.items() if k != "metrics"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
