"""Small paired Russian diagnostic. Scores labels and natural continuations."""
import argparse
import json
import time
from itertools import product
from statistics import mean

from gate0 import ROOT, CODE, config, digest, model, torch
from e0.tokenizer import RWKV_TOKENIZER

HASHES = {
    "0.1B": "e10d7b1930c2644c5c6b194444774d6d82ec8212a78763493149de09aac7d83f",
    "0.4B": "947cb9b8013224e06b112b72204256bec65096cc935a7767ce63d8e3ddef83bb",
}


def examples(natural=False):
    pairs = [("сарай", "подвал"), ("дом", "амбар"), ("погреб", "склад"),
             ("сад", "огород"), ("двор", "гараж"), ("хлев", "навес")]
    items = ["зерно", "сено", "ведро", "молоко"]
    for (a, b), obj in product(pairs, items):
        for i, (here, other) in enumerate(((a, b), (b, a))):
            fact = f"Сегодня {obj} перенесли в {here}."
            question = (f"Значит, сегодня {obj} перенесли в" if natural else
                        f"Куда сегодня перенесли {obj}?\n1. В {a}.\n2. В {b}.\nОтвет:")
            options = (" "+a+".", " "+b+".") if natural else (" 1", " 2")
            yield "direct", f"{fact}\n{question}", i, options
            yield "noise", (f"{fact} Утром шёл дождь. На рынке продавали яблоки. "
                            f"Лопату отнесли в {other}. Вечером пришла почта.\n{question}"), i, options
            yield "update", f"Вчера {obj} перенесли в {other}. {fact}\n{question}", i, options
            ending = (f"Значит, нужно отнести {obj} в" if natural else
                      f"Куда нужно отнести {obj}?\n1. В {a}.\n2. В {b}.\nОтвет:")
            yield "action", (f"Если идёт дождь, отнеси {obj} в {a}. Если сухо, отнеси {obj} в {b}. "
                             f"Сейчас {'идёт дождь' if i == 0 else 'сухо'}.\n"
                             f"{ending}"), i, options


@torch.inference_mode()
def continuations(net, tok, device):
    net.eval()
    rows = []
    for group, prompt, gold, options in examples(True):
        prefix = tok.encode(prompt)
        for option in options:
            ids = tok.encode(prompt + option)
            if ids[:len(prefix)] != prefix:
                raise ValueError("Tokenization changed at prompt boundary")
            rows.append((group, ids, len(prefix), gold))
    scores = []
    for offset in range(0, len(rows), 32):
        block = rows[offset:offset+32]
        width = max(len(ids) for _, ids, _, _ in block)
        x = torch.tensor([ids+[0]*(width-len(ids)) for _,ids,_,_ in block], device=device)
        h = net(x, return_hidden=True)
        positions = [(i, j) for i,(_,ids,b,_) in enumerate(block) for j in range(b,len(ids))]
        idx, pos = torch.tensor(positions, device=device).T
        out = net.head(h[idx, pos-1])
        losses = torch.nn.functional.cross_entropy(out, x[idx, pos], reduction="none")
        # Mean NLL for each completion. Option pairs are unchanged across counterfactuals.
        parts = torch.split(losses, [len(ids)-b for _,ids,b,_ in block])
        scores.extend(torch.stack([s.mean() for s in parts]).tolist())
    tasks = {}
    for i in range(0, len(rows), 2):
        group, _, _, gold = rows[i]
        tasks.setdefault(group, []).append((gold, int(scores[i+1] < scores[i])))
    results = {}
    for group, values in tasks.items():
        hits = [g == p for g,p in values]
        results[group] = dict(n=len(hits), correct=sum(hits), accuracy=mean(hits),
                              paired_correct=sum(a and b for a,b in zip(hits[::2], hits[1::2])))
    return results


@torch.inference_mode()
def evaluate(net, tok, device):
    rows = [(group, tok.encode(text), gold) for group, text, gold, _ in examples()]
    choices = [tok.encode(" 1"), tok.encode(" 2")]
    if any(len(x) != 1 for x in choices):
        raise ValueError("Answer labels must be single tokens")
    labels = [x[0] for x in choices]
    net.eval()
    predictions = {}
    for offset in range(0, len(rows), 32):
        group = rows[offset:offset+32]
        lengths = [len(ids) for _, ids, _ in group]
        padded = [ids + [0]*(max(lengths)-len(ids)) for _, ids, _ in group]
        hidden = net(torch.tensor(padded, device=device), return_hidden=True)
        last = hidden[torch.arange(len(group), device=device), torch.tensor(lengths, device=device)-1]
        logits = net.head(last)
        preferred = logits[:, labels].argmax(dim=-1).tolist()
        free = logits.argmax(dim=-1).tolist()
        for (task, _, gold), pred, top in zip(group, preferred, free):
            predictions.setdefault(task, []).append((gold, pred, top))
    summary = {}
    for task, values in predictions.items():
        hits = [g == p for g, p, _ in values]
        summary[task] = dict(n=len(hits), correct=sum(hits), accuracy=mean(hits),
                             paired_correct=sum(a and b for a,b in zip(hits[::2], hits[1::2])),
                             first_choice=sum(p == 0 for _,p,_ in values),
                             top_is_label=sum(top in labels for _,_,top in values))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=HASHES)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA required for the memory measurement")
    path = CODE / "МОДЕЛИ" / config.CHECKPOINTS[args.size][1]
    if digest(path) != HASHES[args.size]:
        raise ValueError("Unexpected checkpoint hash")
    vocab = ROOT / "inputs/rwkv_vocab_v20230424.txt"
    if digest(vocab) != "e6dee3d4e31b4d5c40ac99508ac6c701ceef4bed681bf2167ce9a908552bca89":
        raise ValueError("Unexpected vocabulary")
    tok = RWKV_TOKENIZER(str(vocab))
    torch.manual_seed(1)
    cfg = config.Config(device="cuda", kernel="torch", model_size=args.size)
    net, info = model.prepare(cfg, str(path))
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = dict(size=args.size, sha256=HASHES[args.size], info=info,
                  torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                  tasks=evaluate(net, tok, "cuda"), natural=continuations(net, tok, "cuda"))
    result["seconds"] = round(time.perf_counter()-start, 3)
    result["eval_MiB"] = round(torch.cuda.max_memory_allocated()/2**20, 1)
    # One disposable update on a short synthetic sequence. No weights saved.
    torch.cuda.reset_peak_memory_stats()
    net.train()
    net.grad_checkpoint = True
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    ids = tok.encode("Утром пришло письмо. В сарае оставили зерно. " * 80)
    x = torch.tensor([ids[:513]], device="cuda")
    logits = net(x[:, :-1])
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten())
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    if not norm.item() > 0:
        raise ValueError("No learning signal")
    optimizer.step()
    torch.cuda.synchronize()
    result.update(train_MiB=round(torch.cuda.max_memory_allocated()/2**20, 1),
                  train_tokens=x.shape[1]-1, loss=loss.item(), grad_norm=norm.item())
    print(json.dumps(result, indent=2))
    with open(args.out, "x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
