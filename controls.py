"""Rebuild E0 controls from local inputs. Never downloads data or trains."""
import argparse
import zlib
import runpy

from gate0 import ROOT, CODE, GATE, digest, np, torch, config, model
from e0 import corpus_screen, data, generate, narrow, tokenizer


def articles(path):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["text"]):
        for item in batch.column(0).to_pylist():
            if item and len(item) >= 400:
                yield item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["syn", "narrow", "wiki", "abc"])
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    args = parser.parse_args()
    folder = ROOT / "inputs"
    out = folder / (args.source + ".npy")
    if out.exists():
        raise FileExistsError(out)
    vocab = folder / "rwkv_vocab_v20230424.txt"
    if digest(vocab) != "e6dee3d4e31b4d5c40ac99508ac6c701ceef4bed681bf2167ce9a908552bca89":
        raise ValueError("Unexpected vocabulary hash")
    tok = tokenizer.RWKV_TOKENIZER(str(vocab))
    cfg = config.Config(device=args.device, kernel="torch")
    if args.source == "abc":
        recipe = runpy.run_path(str(GATE / "make_corpus.py"))
        for key, _, fn in recipe["VARIANTS"]:
            text = "\n\n".join(fn())
            ids = np.asarray(tok.encode(text), dtype=np.int64)
            rows = recipe["to_rows"](ids)
            target = GATE / f"rows-{key}.npy"
            if target.exists():
                if not np.array_equal(rows, np.load(target, allow_pickle=False)):
                    raise ValueError(f"{key}: reconstructed tokens differ")
            else:
                with target.open("xb") as f:
                    np.save(f, rows)
            print(target.name, digest(target))
        return
    if args.source == "syn":
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.manual_seed(1)
        checkpoint = CODE / "МОДЕЛИ" / config.CHECKPOINTS[cfg.model_size][1]
        net, _ = model.prepare(cfg, str(checkpoint))
        # E0 runner._seed_for(cfg.seed, "gen", 0), before the first update.
        seed = ((cfg.seed * 1_000_003 + zlib.crc32(b"gen")) * 1_000_003) % (2**61)
        rng = torch.Generator(device=args.device).manual_seed(seed)
        rows = generate.generate_corpus(net, tok, data.seeds(cfg.lang), 256, cfg, rng, args.device)
    else:
        texts = (articles(folder / "wiki-ru.parquet") if args.source == "wiki"
                 else narrow.texts(cfg.corpus_a_tokens * 6, seed=cfg.seed))
        full = data._tokenize_to_rows(texts, tok, cfg.corpus_a_tokens, cfg.gen_len)
        if len(full) != cfg.corpus_a_tokens // cfg.gen_len:
            raise ValueError("Insufficient text for E0")
        rows = corpus_screen.to_rows(full.reshape(-1), 256, 512, seed=1)
    if rows.shape != (256, 512) or rows.dtype != np.uint16:
        raise ValueError("Invalid control")
    with out.open("xb") as f:
        np.save(f, rows)
    print(out.name, digest(out))


if __name__ == "__main__":
    main()
