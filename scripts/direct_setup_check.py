"""Bounded real-checkpoint construction/loading smoke; never research evidence.

Run construct first, then infer independently for base and candidate. Inference
uses one forward pass, not generation, and records no reasoning or text output.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wsp.model_patches import apply_model_patch, checkpoint_manifest

TENSOR = 'model.language_model.layers.14.mlp.down_proj.weight'


def write_new(path, obj):
    with Path(path).open('x') as handle:
        json.dump(obj, handle, indent=2, allow_nan=False)
        handle.write('\n')


def construct(original, output):
    import torch
    from safetensors import safe_open
    original, output = Path(original).resolve(), Path(output).resolve()
    output.mkdir(exist_ok=False)
    anchor = checkpoint_manifest(original)
    write_new(output / 'original-manifest.json', anchor)
    with safe_open(str(original / anchor['weight_map'][TENSOR]), framework='pt') as handle:
        old = handle.get_slice(TENSOR)[0, :1].clone()
    new = torch.nextafter(old, torch.full_like(old, float('inf')))
    delta = float((new.double() - old.double()).item())
    if not 0 < delta <= 0.001:
        raise ValueError('Unexpected scalar scale; refusing smoke edit')
    limits = {'max_changed': 1, 'max_abs_delta': delta, 'max_l2_delta': delta}
    patch = {'parent_sha256': anchor['sha256'],
             'hypothesis': 'One stored BF16 ULP change for load-path infrastructure validation only; no improvement hypothesis.',
             'edits': [{'tensor': TENSOR, 'operation': 'set', 'indices': [0], 'values': [float(new.item())]}]}
    write_new(output / 'patch.json', patch)
    policy = {'allowed_tensors': [TENSOR], 'step_limits': limits, 'cumulative_limits': limits}
    write_new(output / 'policy.json', policy)
    report = apply_model_patch(original, output / 'candidate', patch, original=original,
                               original_sha256=anchor['sha256'], **policy)
    write_new(output / 'setup-receipt.json', {
        'evidence_kind': 'infrastructure_smoke', 'research_evidence': False,
        'status': 'constructed_not_behaviorally_evaluated',
        'original_sha256': anchor['sha256'], 'candidate_sha256': report['candidate_sha256'],
        'tensor': TENSOR, 'index': 0, 'old_value': float(old.item()),
        'new_value': float(new.item()), 'actual_delta': delta,
        'step': report['step'], 'cumulative': report['cumulative'],
        'candidate_is_research_release': False})
    print(json.dumps({'status': 'constructed', 'output': str(output), 'changed_parameters': report['step']['changed_parameters']}))


def infer(checkpoint, output, expected_value, expected_manifest):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    if Path(output).exists():
        raise FileExistsError(output)
    checkpoint = Path(checkpoint).resolve()
    manifest = checkpoint_manifest(checkpoint)
    if manifest['sha256'] != expected_manifest:
        raise ValueError('Checkpoint identity mismatch')
    torch.manual_seed(0)
    torch.set_num_threads(8)
    started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False)
    model = AutoModelForImageTextToText.from_pretrained(
        str(checkpoint), local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, device_map={'': 'cuda:0'}, attn_implementation='sdpa')
    model.eval()
    parameter = model.get_parameter(TENSOR)
    actual = float(parameter.detach().reshape(-1)[0].cpu())
    if actual != expected_value:
        raise ValueError('Loaded edited scalar does not match receipt')
    # Plain neutral text, deliberately no generation or chain-of-thought data.
    inputs = tokenizer('The robot moves the block onto the table.', return_tensors='pt').to('cuda:0')
    with torch.inference_mode():
        logits = model(**inputs, use_cache=False).logits[0, -1].float()
    if not bool(torch.isfinite(logits).all()):
        raise ValueError('Nonfinite output logits')
    values, indices = torch.topk(logits, 5)
    result = {'evidence_kind': 'infrastructure_smoke', 'research_evidence': False,
        'checkpoint_sha256': manifest['sha256'], 'model_class': type(model).__name__,
        'transformers_version': transformers.__version__, 'torch_version': torch.__version__,
        'dtype': str(parameter.dtype), 'loaded_scalar_value': actual,
        'loading_dtype_policy': 'Explicit BF16 for both arms; source FP32 tensors may be cast at runtime',
        'deterministic_kernels_enforced': False,
        'prompt': 'The robot moves the block onto the table.',
        'input_token_ids': inputs['input_ids'][0].tolist(), 'seed': 0,
        'forward_passes': 1, 'generated_tokens': 0, 'finite_logits': True,
        'top5_token_ids': indices.cpu().tolist(), 'top5_logits': values.cpu().tolist(),
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'cuda_device': torch.cuda.get_device_name(0),
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'elapsed_seconds': time.monotonic() - started,
        'limitations': ['Text-only load/forward smoke, not native multimodal benchmark integration',
                       'No task performance or generalization measured',
                       'Matched seed does not ensure deterministic GPU kernels; top-five logits do not characterize all effects',
                       'No candidate selection or Qwen research release']}
    write_new(output, result)
    print(json.dumps({'status': 'loaded_and_forward_passed', 'output': str(output)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    c = sub.add_parser('construct'); c.add_argument('--original', required=True); c.add_argument('--output', required=True)
    i = sub.add_parser('infer'); i.add_argument('--checkpoint', required=True); i.add_argument('--output', required=True)
    i.add_argument('--expected-value', type=float, required=True); i.add_argument('--expected-manifest', required=True)
    args = parser.parse_args()
    if args.command == 'construct': construct(args.original, args.output)
    else: infer(args.checkpoint, args.output, args.expected_value, args.expected_manifest)


if __name__ == '__main__': main()
