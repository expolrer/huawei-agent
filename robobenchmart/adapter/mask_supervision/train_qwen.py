"""Train a separate Qwen3-VL grounding LoRA; never modify the base model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import signal

from grounding_contract import grounding_prompt, parse_grounding


def box_iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def messages(row, answer=False):
    user = {'role': 'user', 'content': [
        {'type': 'text', 'text': grounding_prompt(row['product'], row['gripper_xy1000'])},
        {'type': 'image', 'image': row['reference']},
        {'type': 'image', 'image': row['image']},
    ]}
    result = [user]
    if answer:
        label = {k: row[k] for k in ('bbox_2d', 'point_2d')}
        label['visible'] = True
        result.append({'role': 'assistant', 'content': json.dumps(label, separators=(',', ':'))})
    return result


def main():
    import fcntl
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--base-model', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--max-steps', type=int, default=300)
    p.add_argument('--accumulation', type=int, default=4)
    p.add_argument('--validate-every', type=int, default=50)
    p.add_argument('--dev-limit', type=int)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / 'training.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    fingerprint = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    source = json.loads(args.manifest.read_text())
    if source.get('official_validation_used') is not False:
        raise ValueError('Refusing data without explicit official-validation exclusion')
    rows = source['samples']
    train = [r for r in rows if r['split'] == 'train' and r['eligible']]
    dev = [r for r in rows if r['split'] == 'dev' and r['eligible']]
    items = sorted({r['item'] for r in rows})
    if {r['id'] for r in train} & {r['id'] for r in dev}:
        raise ValueError('Episode leakage')
    if any(not any(r['item'] == item for r in split) for item in items for split in (train, dev)):
        raise ValueError('Every item needs observable training and development instances')
    if args.dev_limit:
        dev = dev[:args.dev_limit]
    random.seed(17); np.random.seed(17); torch.manual_seed(17); torch.cuda.manual_seed_all(17)
    torch.cuda.set_device(args.device)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    processor = AutoProcessor.from_pretrained(str(args.base_model), local_files_only=True,
                                             min_pixels=128*128, max_pixels=512*512)
    base = Qwen3VLForConditionalGeneration.from_pretrained(str(args.base_model),
              local_files_only=True, torch_dtype=dtype, attn_implementation='sdpa').to(args.device)
    last = args.output / 'last_resume.pt'
    if args.resume:
        state = torch.load(last, map_location='cpu', weights_only=False)
        if state['manifest_sha256'] != fingerprint:
            raise ValueError('Grounding supervision changed during resume')
        if state.get('format_version') != 2:
            raise ValueError('Only atomic bundled format-2 resume checkpoints are supported')
    else:
        if last.exists():
            raise ValueError('Existing training state requires --resume')
        state = None
    targets = [name for name, module in base.named_modules()
               if 'language_model.layers.' in name and name.endswith(('.q_proj', '.v_proj'))
               and isinstance(module, torch.nn.Linear)]
    if not targets:
        raise ValueError('Could not identify Qwen language attention matrices')
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                target_modules=targets, bias='none', task_type='CAUSAL_LM'))
    contract = dict(max_steps=args.max_steps, accumulation=args.accumulation, lr=args.lr,
                    targets=targets, dev_limit=args.dev_limit, validate_every=args.validate_every)
    if state:
        if state['contract'] != contract:
            raise ValueError('Resume optimizer/sampling contract changed')
        set_peft_model_state_dict(model, state['adapter'])
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
                  lambda s: min(1., (s+1)/20) * max(0., 1-(max(0,s-20)/max(1,args.max_steps-20))))
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    start = 0; best_score = (-1., -1.)
    if state:
        optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler']); start = state['step']; best_score = tuple(state['best_score'])
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng']); torch.cuda.set_rng_state_all(state['cuda_rng'])
    stop = [False]
    def stopping(*_): stop[0] = True
    signal.signal(signal.SIGTERM, stopping); signal.signal(signal.SIGINT, stopping)
    log = (args.output / 'metrics.jsonl').open('a', buffering=1)
    def record(value):
        line = json.dumps(value); print(line, flush=True); log.write(line+'\n')
        temp = args.output / 'status.tmp'
        temp.write_text(line); temp.replace(args.output / 'status.json')
    def encode(row, answer):
        text = processor.apply_chat_template(messages(row, answer), tokenize=False,
                                             add_generation_prompt=not answer)
        images = [Image.open(row[k]).convert('RGB') for k in ('reference', 'image')]
        return processor(text=[text], images=images, return_tensors='pt')
    def validate(step):
        model.eval(); result = []
        with torch.inference_mode():
            for row in dev:
                inputs = encode(row, False).to(args.device)
                prediction = model.generate(**inputs, do_sample=False, max_new_tokens=128, use_cache=True)
                text = processor.decode(prediction[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
                parsed = None; error = None; iou = 0.; point_inside = False
                try:
                    parsed = parse_grounding(text.strip())
                    if parsed['visible']:
                        iou = box_iou(parsed['bbox_2d'], row['bbox_2d'])
                        with Image.open(row['mask']) as image:
                            mask = np.asarray(image) > 0
                        x,y = parsed['point_2d']; hh,ww = mask.shape
                        point_inside = bool(mask[min(hh-1,int(y*hh/1000)), min(ww-1,int(x*ww/1000))])
                except (ValueError, KeyError, TypeError, IndexError) as exc:
                    error = str(exc)
                result.append(dict(id=row['id'], item=row['item'], bbox_iou=iou,
                     designated_pass=iou >= .5 and point_inside, point_inside=point_inside,
                     prediction=text, parse_error=error))
        per_item = {item: dict(n=sum(r['item']==item for r in result),
                      pass_rate=float(np.mean([r['designated_pass'] for r in result if r['item']==item])),
                      mean_bbox_iou=float(np.mean([r['bbox_iou'] for r in result if r['item']==item])))
                    for item in sorted({r['item'] for r in result})}
        score = (float(np.mean([v['pass_rate'] for v in per_item.values()])),
                 float(np.mean([v['mean_bbox_iou'] for v in per_item.values()])))
        (args.output / f'dev_step_{step}.json').write_text(json.dumps(dict(
            step=step, macro_pass_rate=score[0], macro_bbox_iou=score[1], per_item=per_item,
            rows=result, dev_scope='held-out training-pool episodes; not official test'), indent=2))
        record(dict(event='validation', step=step, macro_pass_rate=score[0], macro_bbox_iou=score[1], per_item=per_item))
        model.train()
        return score
    def save(step):
        temp = last.with_suffix('.tmp')
        adapter = {k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()}
        torch.save(dict(format_version=2, adapter=adapter, contract=contract, step=step,
                   optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                   scaler=scaler.state_dict(), best_score=best_score, manifest_sha256=fingerprint,
                   python_rng=random.getstate(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state_all()), temp); temp.replace(last)
        # Deployment convenience files are not the authoritative resume commit.
        model.save_pretrained(str(args.output / 'last')); processor.save_pretrained(str(args.output / 'last'))
    record(dict(event='started', train=len(train), dev=len(dev), trainable=sum(p.numel() for p in trainable),
                excluded_ambiguous=sum(not r['eligible'] for r in rows), manifest_sha256=fingerprint,
                base_unchanged=True, max_steps=args.max_steps))
    if not state:
        best_score = validate(0)
        model.save_pretrained(str(args.output / 'best')); processor.save_pretrained(str(args.output / 'best'))
        save(0)
    optimizer.zero_grad(set_to_none=True)
    step = start
    try:
        overflow_attempts = 0
        while step < args.max_steps:
            model.train(); value = 0.
            for _ in range(args.accumulation):
                item = random.choice(items)
                row = random.choice([r for r in train if r['item'] == item])
                full = encode(row, True).to(args.device); prefix = encode(row, False)
                labels = full.input_ids.clone(); length = prefix.input_ids.shape[1]
                if not torch.equal(full.input_ids[0, :length].cpu(), prefix.input_ids[0]):
                    raise ValueError('Chat prefix is not an exact token prefix')
                labels[:, :length] = -100
                if not (labels != -100).any() or full.input_ids.shape[1] > 2048:
                    raise ValueError('Invalid grounding token supervision length')
                with torch.autocast('cuda', dtype=dtype):
                    loss = model(**full, labels=labels, use_cache=False).loss
                if not torch.isfinite(loss): raise FloatingPointError('Non-finite Qwen loss')
                value += float(loss.detach()) / args.accumulation
                scaler.scale(loss / args.accumulation).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.)
            if not torch.isfinite(grad_norm) and not scaler.is_enabled():
                raise FloatingPointError('Non-finite Qwen gradients; preserve the last committed checkpoint')
            previous_scale = scaler.get_scale()
            scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
            if scaler.get_scale() < previous_scale:
                overflow_attempts += 1
                record(dict(event='amp_overflow', completed_step=step, consecutive=overflow_attempts))
                if overflow_attempts >= 32:
                    raise FloatingPointError('Repeated Qwen AMP overflow; no false step advancement')
                continue
            overflow_attempts = 0
            scheduler.step(); step += 1
            record(dict(event='training', step=step, loss=value, lr=scheduler.get_last_lr()[0]))
            if step % args.validate_every == 0 or step == args.max_steps:
                score = validate(step)
                if score > best_score:
                    best_score = score; model.save_pretrained(str(args.output / 'best'))
                    processor.save_pretrained(str(args.output / 'best'))
                save(step)
            elif step % 10 == 0:
                save(step)
            if stop[0]: break
    except BaseException as exc:
        record(dict(event='error', completed_step=step, error=repr(exc),
                    checkpoint='last previously committed atomic resume state'))
        raise
    else:
        save(step)
    record(dict(event='paused' if stop[0] else 'complete', step=step, best_score=best_score,
                closed_loop_evaluation_started=False))


if __name__ == '__main__':
    main()
