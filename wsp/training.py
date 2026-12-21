"""Reviewed action distillation for a robotics weight-editing Qwen agent.

Validation and export deliberately have no ML dependencies. Training imports the
ML stack only after provenance, partition, and action checks have passed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
from typing import Any

from wsp.patches import validate_patch


class DatasetError(ValueError):
    """Dataset cannot be admitted to editor training."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def load_manifest(path: Path) -> dict[str, set[str]]:
    raw = json.loads(path.read_text())
    result: dict[str, set[str]] = {}
    for split in ("train", "validation", "test"):
        values = raw.get(f"{split}_task_ids")
        if not isinstance(values, list) or not values:
            raise DatasetError(f"manifest needs nonempty {split}_task_ids")
        if any(not isinstance(v, str) or not v.strip() for v in values):
            raise DatasetError("task IDs must be nonempty strings")
        if len(values) != len(set(values)):
            raise DatasetError(f"duplicate IDs in {split} partition")
        result[split] = set(values)
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if result[left] & result[right]:
            raise DatasetError(f"task leakage between {left} and {right}")
    return result


def _messages(messages: Any) -> list[dict[str, str]]:
    if not isinstance(messages, list) or len(messages) < 2:
        raise DatasetError("messages must include context and a final assistant action")
    clean = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise DatasetError("messages permit only role/content, not hidden reasoning fields")
        role, content = message["role"], message["content"]
        if role not in {"system", "user", "assistant", "tool"}:
            raise DatasetError("unsupported message role")
        if role == "system" and index != 0:
            raise DatasetError("system message must be first")
        if not isinstance(content, str) or not content.strip():
            raise DatasetError("message content must be nonempty text")
        if "<think>" in content or "</think>" in content:
            raise DatasetError("reasoning traces are not training targets or context")
        clean.append({"role": role, "content": content})
    if clean[-1]["role"] != "assistant" or not any(m["role"] == "user" for m in clean[:-1]):
        raise DatasetError("final message must be assistant action after user context")
    try:
        action = json.loads(clean[-1]["content"])
        _canonical(action)
    except (ValueError, TypeError) as exc:
        raise DatasetError("final assistant action must be finite JSON") from exc
    if not isinstance(action, dict) or not action:
        raise DatasetError("final assistant action must be a nonempty JSON object")
    validate_patch(action)
    return clean


def _evidence(review: Any, evaluation: Any, root: Path, row: dict[str, Any], action: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(review, dict) or review.get("verdict") != "accept":
        raise DatasetError("independent review must accept the supervised action")
    if not isinstance(review.get("reviewer_id"), str) or not review["reviewer_id"].strip():
        raise DatasetError("reviewer_id is required")
    if not isinstance(evaluation, dict) or evaluation.get("split") != "train" or evaluation.get("passed") is not True:
        raise DatasetError("accepted train-only evaluation evidence is required")
    artifact = evaluation.get("artifact")
    if not isinstance(artifact, str) or not artifact:
        raise DatasetError("evaluation artifact path is required")
    path = Path(artifact)
    if not path.is_absolute():
        path = root / path
    if not path.is_file():
        raise DatasetError(f"evaluation artifact missing: {path}")
    digest = sha256_file(path)
    if evaluation.get("sha256") != digest:
        raise DatasetError("evaluation artifact SHA256 is required and must match")
    artifact_data = json.loads(path.read_text())
    if not isinstance(artifact_data, dict) or artifact_data.get("kind") != "accepted_patch" or artifact_data.get("gate_passed") is not True:
        raise DatasetError("evidence must be a runner-produced accepted_patch with passing deterministic gate")
    for identity in ("task_id", "benchmark_id", "run_id"):
        if artifact_data.get(identity) != row[identity]:
            raise DatasetError(f"evaluation artifact {identity} does not match record")
    patch_digest = hashlib.sha256(json.dumps(action, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if artifact_data.get("patch_sha256") != patch_digest:
        raise DatasetError("evaluation artifact is not bound to the supervised patch")
    if artifact_data.get("parent_sha256") != action["parent_sha256"]:
        raise DatasetError("evaluation artifact parent does not match patch")
    candidate = artifact_data.get("candidate_sha256")
    if not isinstance(candidate, str) or not re.fullmatch(r"[0-9a-f]{64}", candidate):
        raise DatasetError("evaluation artifact needs candidate checkpoint SHA256")
    recorded_review = artifact_data.get("review")
    if not isinstance(recorded_review, dict) or recorded_review.get("verdict") != "accept" or recorded_review.get("reviewer_id") != review["reviewer_id"]:
        raise DatasetError("evaluation artifact review is absent or mismatched")
    if any(not isinstance(artifact_data.get(split), dict) or not artifact_data[split] for split in ("practice", "selection")):
        raise DatasetError("evaluation artifact needs practice and selection results")
    return {"review": review, "evaluation": {**evaluation, "artifact": str(path.resolve()), "sha256": digest}}


def validate_dataset(input_path: Path, manifest_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    partitions = load_manifest(manifest_path)
    records = []
    seen = set()
    for line_number, line in enumerate(input_path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("split") != "train":
                raise DatasetError("only train records are admissible")
            for field in ("task_id", "benchmark_id", "run_id", "source_model"):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise DatasetError(f"missing {field}")
            if row["task_id"] not in partitions["train"]:
                raise DatasetError("task is absent from train partition or belongs to held-out partition")
            if row.get("accepted") is True:
                messages = _messages(row.get("messages"))
                evidence = _evidence(row.get("review"), row.get("evaluation"), input_path.parent, row, json.loads(messages[-1]["content"]))
                kind = "accepted_action"
            elif row.get("accepted") is False and "corrected_messages" in row:
                messages = _messages(row["corrected_messages"])
                evidence = _evidence(row.get("correction_review"), row.get("correction_evaluation"), input_path.parent, row, json.loads(messages[-1]["content"]))
                kind = "reviewed_correction"
            else:
                raise DatasetError("rejected actions need an independently reviewed, evaluated correction")
            key = hashlib.sha256(_canonical({"task_id": row["task_id"], "messages": messages}).encode()).hexdigest()
            if key in seen:
                raise DatasetError("duplicate training conversation")
            seen.add(key)
            records.append({
                **{field: row[field] for field in ("task_id", "benchmark_id", "run_id", "source_model")},
                "split": "train", "accepted": True, "example_kind": kind,
                "messages": messages, **evidence,
            })
        except (ValueError, TypeError, KeyError) as exc:
            raise DatasetError(f"line {line_number}: {exc}") from exc
    if not records:
        raise DatasetError("no training examples; collect successful reviewed repair actions first")
    metadata = {
        "input_sha256": sha256_file(input_path),
        "manifest_sha256": sha256_file(manifest_path),
        "normalized_sha256": hashlib.sha256("\n".join(_canonical(r) for r in records).encode()).hexdigest(),
        "examples": len(records),
        "tasks": sorted({r["task_id"] for r in records}),
        "benchmarks": sorted({r["benchmark_id"] for r in records}),
        "source_models": sorted({r["source_model"] for r in records}),
    }
    return records, metadata


def encode_example(tokenizer: Any, messages: list[dict[str, str]], max_length: int) -> dict[str, list[int]]:
    """Mask all context, including previous assistant attempts, from the loss."""
    prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    if not full.startswith(prefix):
        raise DatasetError("chat template does not preserve the generation prefix; refusing ambiguous loss mask")
    prompt_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise DatasetError("tokenization changes at action boundary; refusing ambiguous loss mask")
    if len(full_ids) > max_length:
        raise DatasetError("example exceeds max length; shorten context explicitly, do not truncate the target")
    if len(full_ids) <= len(prompt_ids):
        raise DatasetError("empty assistant target")
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids),
            "labels": [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]}


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def base_identity(model: str, revision: str) -> str:
    """Normalize an HF ID and its standard cached snapshot without guessing aliases."""
    path = Path(model).expanduser()
    if path.is_dir():
        path = path.resolve()
        if path.name != revision or path.parent.name != "snapshots":
            raise DatasetError("local base must be an immutable HF snapshots/<revision> directory")
        cache_name = path.parent.parent.name
        if cache_name.startswith("models--"):
            pieces = cache_name.split("--", 2)
            if len(pieces) == 3 and pieces[1] and pieces[2]:
                return pieces[1] + "/" + pieces[2]
        return str(path)
    if path.is_absolute() or model.startswith("."):
        raise DatasetError("local base snapshot directory does not exist")
    if not re.fullmatch(r"[^/\s]+/[^/\s]+", model):
        raise DatasetError("base model must be an HF organization/model ID or pinned local snapshot")
    return model


def artifact_hashes(folder: Path) -> dict[str, str]:
    return {str(p.relative_to(folder)): sha256_file(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def validate_initial_adapter(path: Path, *, model: str, revision: str, output: Path,
                             expected_sha256: str, rank: int) -> dict[str, Any]:
    """Check parent provenance/integrity before loading ML dependencies or allocating a model."""
    path, output = Path(path).resolve(), Path(output).resolve()
    if path == output or path in output.parents or output in path.parents:
        raise DatasetError("training output must not overlap the initial adapter directory")
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise DatasetError("--init-adapter-sha256 must be the trusted SHA256 of parent adapter_model.safetensors")
    required = ["adapter_model.safetensors", "adapter_config.json", "training_provenance.json"]
    if any(not (path / name).is_file() for name in required):
        raise DatasetError("initial adapter requires weights, adapter_config.json and completed training_provenance.json")
    hashes = artifact_hashes(path)
    if hashes["adapter_model.safetensors"] != expected_sha256:
        raise DatasetError("initial adapter weight SHA256 mismatch")
    provenance = json.loads((path / "training_provenance.json").read_text())
    adapter_config = json.loads((path / "adapter_config.json").read_text())
    if not isinstance(provenance, dict) or provenance.get("status") != "completed":
        raise DatasetError("initial adapter training must have completed")
    if provenance.get("base_revision") != revision:
        raise DatasetError("initial adapter base revision does not match the requested pinned base")
    identity = base_identity(model, revision)
    recorded_model = provenance.get("base_model")
    if not isinstance(recorded_model, str) or base_identity(recorded_model, revision) != identity:
        raise DatasetError("initial adapter base identity does not match the requested model")
    if provenance.get("base_identity", identity) != identity:
        raise DatasetError("initial adapter recorded base identity is inconsistent")
    if not isinstance(adapter_config, dict) or adapter_config.get("peft_type") != "LORA":
        raise DatasetError("initial adapter must be a LoRA adapter")
    config_model = adapter_config.get("base_model_name_or_path")
    if not isinstance(config_model, str) or base_identity(config_model, revision) != identity:
        raise DatasetError("initial adapter configuration points at a different base model")
    if adapter_config.get("revision") not in (None, revision):
        raise DatasetError("initial adapter configuration has a conflicting revision")
    if adapter_config.get("r") != rank or provenance.get("lora_rank") != rank:
        raise DatasetError("continuation rank must match the existing adapter rank")
    if (adapter_config.get("bias", "none") != "none" or adapter_config.get("modules_to_save")
            or adapter_config.get("use_dora") or adapter_config.get("rank_pattern")):
        raise DatasetError("continuation supports the existing plain language-MLP LoRA recipe only")
    recorded_hashes = provenance.get("artifact_hashes", {})
    if not isinstance(recorded_hashes, dict) or any(hashes.get(name) != sha for name, sha in recorded_hashes.items()):
        raise DatasetError("initial adapter artifacts do not match recorded provenance hashes")
    if provenance.get("adapter_sha256", expected_sha256) != expected_sha256:
        raise DatasetError("initial adapter recorded weight hash is inconsistent")
    lineage = provenance.get("lineage", [])
    if not isinstance(lineage, list) or any(not isinstance(item, dict) for item in lineage):
        raise DatasetError("initial adapter lineage must be a list of provenance records")
    return {"path": str(path), "adapter_sha256": expected_sha256, "artifact_hashes": hashes,
            "base_identity": identity, "base_revision": revision, "lineage": lineage,
            "training_provenance_sha256": hashes["training_provenance.json"]}


def assert_parent_unchanged(parent: dict[str, Any]) -> None:
    if artifact_hashes(Path(parent["path"])) != parent["artifact_hashes"]:
        raise DatasetError("initial adapter artifacts changed during continuation; candidate is not accepted")


def load_trainable_parent(model: Any, parent: dict[str, Any]) -> Any:
    """Load one existing adapter and verify its values before any optimizer step."""
    import torch
    from peft import PeftModel
    from peft.utils.save_and_load import get_peft_model_state_dict
    from safetensors.torch import load_file

    expected = load_file(str(Path(parent["path"]) / "adapter_model.safetensors"), device="cpu")
    if not expected:
        raise DatasetError("initial adapter has no tensors")
    for name, tensor in expected.items():
        if (not tensor.is_floating_point() or not bool(torch.isfinite(tensor).all())
                or ".mlp." not in name or not (name.endswith(".lora_A.weight") or name.endswith(".lora_B.weight"))
                or any(part in name.lower() for part in ("visual", "vision"))):
            raise DatasetError("initial adapter must contain finite language-MLP LoRA A/B tensors only")
    loaded = PeftModel.from_pretrained(model, parent["path"], is_trainable=True,
                                       local_files_only=True, strict_adapter_check="error")
    actual = get_peft_model_state_dict(loaded)
    if set(actual) != set(expected) or any(not torch.equal(actual[name].detach().cpu(),
                                                         expected[name].to(actual[name].dtype)) for name in expected):
        raise DatasetError("loaded initial adapter values do not match the saved parent")
    trainable = [name for name, tensor in loaded.named_parameters() if tensor.requires_grad]
    if not trainable or any(".lora_" not in name or ".mlp." not in name
                            or any(part in name.lower() for part in ("visual", "vision")) for name in trainable):
        raise DatasetError("continuation unexpectedly exposes non-language-LoRA trainable parameters")
    assert_parent_unchanged(parent)
    return loaded


def train(args: argparse.Namespace, records: list[dict[str, Any]], metadata: dict[str, Any]) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise DatasetError("--revision must be an immutable 40-character Hugging Face commit SHA")
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise DatasetError("training output must be absent or empty; existing adapters are immutable")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise DatasetError("learning rate must be finite and positive")
    if min(args.steps, args.max_length, args.rank, args.gradient_accumulation) < 1:
        raise DatasetError("steps, max length, rank and gradient accumulation must be positive")
    identity = base_identity(args.model, args.revision)
    initial = getattr(args, "init_adapter", None)
    initial_sha = getattr(args, "init_adapter_sha256", None)
    if bool(initial) != bool(initial_sha):
        raise DatasetError("--init-adapter and --init-adapter-sha256 must be supplied together")
    parent = validate_initial_adapter(initial, model=args.model, revision=args.revision, output=output,
                                       expected_sha256=initial_sha, rank=args.rank) if initial else None
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, TaskType, get_peft_model

    set_seed(args.seed)
    kwargs = {"revision": args.revision, "trust_remote_code": False, "local_files_only": args.local_files_only}
    config = AutoConfig.from_pretrained(args.model, **kwargs)
    if "qwen" not in config.model_type.lower():
        raise DatasetError("this workflow updates Qwen editors; select a Qwen base")
    tokenizer = AutoTokenizer.from_pretrained(args.model, **kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    examples = [encode_example(tokenizer, row["messages"], args.max_length) for row in records]
    loader = AutoModelForImageTextToText if config.model_type in {"qwen3_5", "qwen3_5_moe", "qwen3_vl", "qwen2_5_vl"} else AutoModelForCausalLM
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = loader.from_pretrained(args.model, torch_dtype=torch.bfloat16 if use_bf16 else torch.float32, **kwargs)
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    # Match language MLP layers only: never unintentionally adapt vision modules.
    modules = [name for name, module in model.named_modules()
               if isinstance(module, torch.nn.Linear) and ".mlp." in name
               and name.rsplit(".", 1)[-1] in {"gate_proj", "up_proj", "down_proj"}
               and not any(part in name.lower() for part in ("visual", "vision"))]
    if not modules:
        raise DatasetError("no supported language MLP projections found for LoRA")
    if parent:
        model = load_trainable_parent(model, parent)
    else:
        model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.rank * 2,
                               lora_dropout=0.05, target_modules=modules, bias="none", task_type=TaskType.CAUSAL_LM))
    model.enable_input_require_grads()

    def collate(batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        length = max(len(row["input_ids"]) for row in batch)
        result = {}
        for key, fill in (("input_ids", tokenizer.pad_token_id), ("attention_mask", 0), ("labels", -100)):
            result[key] = torch.tensor([row[key] + [fill] * (length - len(row[key])) for row in batch], dtype=torch.long)
        return result

    output.mkdir(parents=True, exist_ok=True)
    provenance = {**metadata, "base_model": args.model, "base_identity": identity, "base_revision": args.revision,
                  "seed": args.seed, "max_steps": args.steps, "max_length": args.max_length,
                  "learning_rate": args.learning_rate, "lora_rank": args.rank,
                  "gradient_accumulation": args.gradient_accumulation, "target_modules": modules,
                  "versions": {name: _version(name) for name in ("torch", "transformers", "peft", "accelerate")},
                  "training_scope": "text action distillation; frozen vision backbone", "status": "started",
                  "update_kind": "continued_lora_sft" if parent else "initial_lora_sft",
                  "parent_adapter": parent,
                  "lineage": (parent["lineage"] + [{k: parent[k] for k in ("path", "adapter_sha256", "training_provenance_sha256", "base_revision")}]) if parent else []}
    (output / "training_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    settings = TrainingArguments(output_dir=str(output), per_device_train_batch_size=1,
                gradient_accumulation_steps=args.gradient_accumulation, max_steps=args.steps,
                learning_rate=args.learning_rate, bf16=use_bf16, gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False}, save_strategy="no", report_to="none",
                logging_steps=1, seed=args.seed, data_seed=args.seed, remove_unused_columns=False)
    trainer = Trainer(model=model, args=settings, train_dataset=examples, data_collator=collate)
    result = trainer.train()
    if parent:
        assert_parent_unchanged(parent)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    if parent:
        assert_parent_unchanged(parent)
    saved_hashes = artifact_hashes(output)
    saved_hashes.pop("training_provenance.json", None)
    provenance.update(status="completed", metrics=result.metrics, artifact_hashes=saved_hashes,
                      adapter_sha256=saved_hashes["adapter_model.safetensors"])
    (output / "training_provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    return provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for command in ("validate", "export", "train"):
        sub = subs.add_parser(command)
        sub.add_argument("--input", type=Path, required=True)
        sub.add_argument("--manifest", type=Path, required=True)
        if command != "validate":
            sub.add_argument("--output", required=True)
        if command == "train":
            sub.add_argument("--model", required=True)
            sub.add_argument("--revision", required=True)
            sub.add_argument("--steps", type=int, default=100)
            sub.add_argument("--max-length", type=int, default=2048)
            sub.add_argument("--rank", type=int, default=8)
            sub.add_argument("--learning-rate", type=float, default=2e-5)
            sub.add_argument("--gradient-accumulation", type=int, default=8)
            sub.add_argument("--seed", type=int, default=42)
            sub.add_argument("--local-files-only", action="store_true")
            sub.add_argument("--init-adapter", type=Path,
                             help="Continue training one existing LoRA adapter instead of initializing a new one")
            sub.add_argument("--init-adapter-sha256", help="Trusted SHA256 of the parent adapter_model.safetensors")
    args = parser.parse_args(argv)
    try:
        records, metadata = validate_dataset(args.input, args.manifest)
        if args.command == "export":
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x") as stream:
                stream.write("\n".join(_canonical(row) for row in records) + "\n")
            metadata["export_path"] = str(output)
        elif args.command == "train":
            metadata = train(args, records, metadata)
        print(json.dumps(metadata, indent=2, allow_nan=False))
        return 0
    except (DatasetError, OSError, ImportError, ValueError) as exc:
        parser.exit(2, f"training blocked: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
