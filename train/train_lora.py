from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.leak import is_same_answer, leaks_answer
from app.tutor import SYSTEM_PROMPT, reference_json, user_message

BASE_ID = "Qwen/Qwen3.5-0.8B"
TARGET_RE = (r"^(?!.*(visual|mtp)).*layers\.\d+\.(self_attn|mlp|linear_attn)\."
             r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|out_proj)$")


def load_rows(path: Path) -> list[dict]:
    import csv
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def clean_rows(rows: list[dict]) -> list[dict]:
    out, dropped = [], 0
    for r in rows:
        if not r.get("ref_diagnosis") or not r.get("ref_hints"):
            dropped += 1
            continue
        ref = json.loads(reference_json(r))
        text = " ".join([ref["diagnosis"], *ref["hint_steps"], ref["check_question"]])
        if not is_same_answer(r["student_answer"], r["correct_answer"]) and \
                leaks_answer(text, r["correct_answer"], r["task"]):
            dropped += 1
            continue
        out.append(r)
    print(f"SFT-примеров: {len(out)} (отброшено {dropped})")
    return out


def encode(tok, row: dict, max_len: int) -> dict | None:
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message(row)}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)
    answer = reference_json(row) + "<|im_end|>\n"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer, add_special_tokens=False)["input_ids"]
    ids = p_ids + a_ids
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": [-100] * len(p_ids) + a_ids}


def batches(examples: list[dict], bs: int, pad_id: int, shuffle: bool, seed: int):
    idx = list(range(len(examples)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    for i in range(0, len(idx), bs):
        chunk = [examples[j] for j in idx[i:i + bs]]
        n = max(len(e["input_ids"]) for e in chunk)
        n = (n + 63) // 64 * 64
        ids = torch.full((len(chunk), n), pad_id, dtype=torch.long)
        lab = torch.full((len(chunk), n), -100, dtype=torch.long)
        att = torch.zeros((len(chunk), n), dtype=torch.long)
        for k, e in enumerate(chunk):
            L = len(e["input_ids"])
            ids[k, :L] = torch.tensor(e["input_ids"])
            lab[k, :L] = torch.tensor(e["labels"])
            att[k, :L] = 1
        yield ids, lab, att


def load_model(model_id: str, dtype):
    try:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype)
    return model


def merge_into_safetensors(peft_model, src_dir: Path, out_dir: Path) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file

    deltas = {}
    for name, module in peft_model.named_modules():
        if not hasattr(module, "lora_A") or "default" not in getattr(module, "lora_A", {}):
            continue
        m = re.search(r"layers\.\d+\..*$", name)
        key = f"model.language_model.{m.group(0)}.weight"
        A = module.lora_A["default"].weight.detach().float().cpu()
        B = module.lora_B["default"].weight.detach().float().cpu()
        deltas[key] = (B @ A) * module.scaling["default"]
    print(f"LoRA-слоёв для слияния: {len(deltas)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for f in src_dir.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors"):
            shutil.copy2(f, out_dir / f.name)
    used = set()
    for st in sorted(src_dir.glob("*.safetensors")):
        tensors, meta = {}, None
        with safe_open(str(st), framework="pt") as fh:
            meta = fh.metadata()
            for k in fh.keys():
                t = fh.get_tensor(k)
                if k in deltas:
                    t = (t.float() + deltas[k]).to(t.dtype)
                    used.add(k)
                tensors[k] = t.contiguous()
        save_file(tensors, str(out_dir / st.name), metadata=meta or {"format": "pt"})
    missing = set(deltas) - used
    if missing:
        raise RuntimeError(f"не нашлись тензоры для слияния: {sorted(missing)[:5]}")
    print(f"слито {len(used)} тензоров -> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE_ID)
    ap.add_argument("--train", default=str(ROOT / "data" / "train.csv"))
    ap.add_argument("--extra", nargs="*", default=[], help="доп. CSV в том же формате")
    ap.add_argument("--out", default=str(ROOT / "work" / "merged"))
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    src_dir = Path(args.model) if Path(args.model).is_dir() else Path(snapshot_download(args.model))
    tok = AutoTokenizer.from_pretrained(src_dir)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")

    rows = load_rows(Path(args.train))
    for extra in args.extra:
        rows += load_rows(Path(extra))
    rows = clean_rows(rows)
    if args.limit:
        rows = rows[:args.limit]
    examples = [e for e in (encode(tok, r, args.max_len) for r in rows) if e]
    lens = sorted(len(e["input_ids"]) for e in examples)
    print(f"примеров: {len(examples)}, длина токенов: медиана {lens[len(lens)//2]}, макс {lens[-1]}")

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if bf16 else torch.float16
    device = "cuda" if cuda else "cpu"
    model = load_model(str(src_dir), torch.bfloat16 if bf16 else torch.float32)
    model.config.use_cache = False
    lcfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05,
                      target_modules=TARGET_RE, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    model.to(device).train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(examples) / args.bs / args.accum)
    total = args.max_steps or int(steps_per_epoch * args.epochs)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and not bf16)

    step, micro, t0, run_loss, logged = 0, 0, time.time(), 0.0, 0
    epoch = 0
    while step < total:
        for ids, lab, att in batches(examples, args.bs, pad_id, True, args.seed + epoch):
            ids, lab, att = ids.to(device), lab.to(device), att.to(device)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=cuda):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / args.accum
            scaler.scale(loss).backward()
            run_loss += loss.item()
            micro += 1
            if micro % args.accum:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            logged += 1
            if step <= 5 or step % 10 == 0 or step == total:
                print(f"step {step}/{total} loss {run_loss / logged:.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
                run_loss, logged = 0.0, 0
            if step >= total:
                break
        epoch += 1

    model.eval()
    merge_into_safetensors(model, src_dir, Path(args.out))
    (Path(args.out) / "train_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
