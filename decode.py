"""
Giải mã tự hồi quy cho Transformer From-Scratch: Greedy Search & Beam Search (B=4).
Xuất file predictions chuẩn hóa (Subject | Predicate | Object).
Owner: Doãn Duy Lợi (24021549) - Lead: Data Pipeline & Training Strategy
"""


def main() -> None:
    raise NotImplementedError("Implement Greedy & Beam Search decoding.")
    parser = argparse.ArgumentParser(
        description="Giải mã tự hồi quy (Greedy / Beam Search) cho Transformer From-Scratch."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument(
        "--checkpoint", type=str, default="outputs/checkpoints/scratch/best_model.pt"
    )
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--method", type=str, default="beam", choices=["greedy", "beam"])
    parser.add_argument("--beam_size", type=int, default=None)
    parser.add_argument("--length_penalty", type=float, default=0.6)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    set_seed(config.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scratch_cfg = config.get("scratch", {})
    beam_size = args.beam_size if args.beam_size is not None else scratch_cfg.get("beam_size", 4)
    max_length = scratch_cfg.get("max_length", 256)

    tok_dir = config.get("tokenizer", {}).get("save_dir", "tokenizer/artifacts")
    tokenizer = BPETokenizerWrapper.load(tok_dir)

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {ckpt_path}")

    model, ckpt_meta = load_model_from_checkpoint(ckpt_path, tokenizer.vocab_size, device, config)

    data_dir = Path(config.get("data", {}).get("processed_dir", "data/processed"))
    data_file = data_dir / f"{args.split}.json"
    dataloader = get_dataloader(
        data_file,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        shuffle=False,
        max_length=max_length,
    )

    out_dir = Path(config.get("eval", {}).get("predictions_dir", "outputs/predictions"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = (
        Path(args.output) if args.output else out_dir / f"scratch_{args.method}_{args.split}.json"
    )

    print("=" * 70)
    print(f"GIẢI MÃ TỰ HỒI QUY ({args.method.upper()}) — Transformer From-Scratch")
    print(f"Checkpoint: {ckpt_path} (Epoch {ckpt_meta.get('epoch', '?')})")
    print(
        f"Split: {args.split} | Beam size: {beam_size} | Max len: {args.max_len} | Device: {device}"
    )
    print("=" * 70)

    predictions: list[dict[str, Any]] = []
    start_time = time.time()

    for batch in dataloader:
        src_ids = batch["src_ids"].to(device)
        src_mask = batch["src_mask"].to(device)

        if args.method == "greedy":
            out_ids = greedy_decode(
                model=model,
                src_ids=src_ids,
                src_mask=src_mask,
                bos_id=tokenizer.bos_token_id,
                eos_id=tokenizer.eos_token_id,
                pad_id=tokenizer.pad_token_id,
                max_len=args.max_len,
            )
        else:
            out_ids = beam_search_decode(
                model=model,
                src_ids=src_ids,
                src_mask=src_mask,
                beam_size=beam_size,
                bos_id=tokenizer.bos_token_id,
                eos_id=tokenizer.eos_token_id,
                pad_id=tokenizer.pad_token_id,
                max_len=args.max_len,
                length_penalty=args.length_penalty,
            )

        for i in range(out_ids.size(0)):
            pred_text = tokenizer.decode(out_ids[i], skip_special_tokens=True)
            parsed_triples = parse_triplet(pred_text)
            reference_triples = [tuple(t) for t in batch["triples"][i]]
            prediction_record = build_prediction_record(
                sample_id=batch["ids"][i],
                category=batch["categories"][i],
                text=batch["src_texts"][i],
                raw_output=pred_text,
                reference_triples=reference_triples,
                predicted_triples=parsed_triples,
            )
            prediction_record.update(
                {
                    "num_triples": batch["num_triples"][i],
                    "gold_text": batch["tgt_texts"][i],
                    "gold_triples": batch["triples"][i],
                    "pred_text": pred_text,
                    "pred_triples": prediction_record["predicted_triples"],
                }
            )
            predictions.append(prediction_record)
            if args.max_samples is not None and len(predictions) >= args.max_samples:
                break

        if args.max_samples is not None and len(predictions) >= args.max_samples:
            break

    elapsed = time.time() - start_time

    payload = {
        "method": args.method,
        "beam_size": beam_size if args.method == "beam" else 1,
        "length_penalty": args.length_penalty if args.method == "beam" else 0.0,
        "checkpoint": str(ckpt_path),
        "split": args.split,
        "num_samples": len(predictions),
        "elapsed_sec": round(elapsed, 2),
        "predictions": predictions,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[OK] Đã giải mã {len(predictions)} mẫu trong {elapsed:.2f}s -> {out_path}")


if __name__ == "__main__":
    main()
