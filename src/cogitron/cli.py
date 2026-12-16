"""Cogitron CLI — ingest, train, rsi, generate, info."""

from __future__ import annotations

import json
from pathlib import Path

import click

from cogitron import __version__
from cogitron.config import deep_update, load_config, save_config


def _cfg(config: str, overrides: dict | None = None) -> dict:
    cfg = load_config(config)
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg


@click.group(invoke_without_command=True, no_args_is_help=False)
@click.version_option(__version__, prog_name="cogitron")
@click.pass_context
def main(ctx: click.Context) -> None:
    """Cogitron — train a GPT-style LLM from scratch (config-driven + HF ingest + RSI).

    Run without a subcommand to open the autonomous dashboard.
    """
    if ctx.invoked_subcommand is None:
        ctx.invoke(dashboard_cmd, host=None, port=None, no_browser=False, config="configs/default.yaml")


@main.command("ingest")
@click.option(
    "--source",
    "-s",
    required=True,
    help="HF dataset (hf://wikitext/wikitext-2-raw-v1) or local file/dir of .txt/.jsonl",
)
@click.option("--out", "-o", default=None, help="Output dir (default: config data.processed_dir)")
@click.option("--config", "-c", default="configs/default.yaml", show_default=True)
@click.option("--text-column", default=None, help="HF text column name")
@click.option("--license", "license_name", default=None, help="Dataset license identifier")
@click.option("--source-revision", default=None, help="Dataset revision/commit identifier")
@click.option("--split", default=None, help="HF split name (train/validation/...)")
@click.option("--max-samples", type=int, default=None, help="Cap number of documents")
@click.option("--train-ratio", type=float, default=None, help="Train split ratio")
@click.option("--test-ratio", type=float, default=None, help="Held-out test split ratio")
@click.option(
    "--tokenizer",
    "tokenizer_backend",
    type=click.Choice(["tiktoken_gpt2", "hf", "train_bpe"]),
    default=None,
    help="Override tokenizer backend",
)
def ingest_cmd(
    source: str,
    out: str | None,
    config: str,
    text_column: str | None,
    license_name: str | None,
    source_revision: str | None,
    split: str | None,
    max_samples: int | None,
    train_ratio: float | None,
    test_ratio: float | None,
    tokenizer_backend: str | None,
) -> None:
    """Ingest data from Hugging Face or local files into processed datasets + tokenizer."""
    from cogitron.data.ingest import ingest

    cfg = _cfg(config)
    data = cfg.setdefault("data", {})
    tok = cfg.setdefault("tokenizer", {})
    out_dir = out or data.get("processed_dir", "data/processed")
    if tokenizer_backend:
        tok["backend"] = tokenizer_backend
    if max_samples is not None:
        data["max_samples"] = max_samples
    if train_ratio is not None:
        data["train_ratio"] = train_ratio
    if test_ratio is not None:
        data["test_ratio"] = test_ratio
    if text_column:
        data["text_column"] = text_column

    meta = ingest(
        source,
        out_dir,
        text_column=data.get("text_column", "text"),
        train_ratio=float(data.get("train_ratio", 0.90)),
        test_ratio=(float(data["test_ratio"]) if data.get("test_ratio") is not None else None),
        max_samples=data.get("max_samples"),
        seed=int(data.get("shuffle_seed", 42)),
        tokenizer_cfg=tok,
        split=split,
        license_name=license_name,
        source_revision=source_revision,
    )
    # keep config paths aligned
    data["processed_dir"] = str(out_dir)
    data["train_path"] = meta["train_path"]
    data["val_path"] = meta["val_path"]
    data["test_path"] = meta["test_path"]
    cfg["model"]["vocab_size"] = meta["vocab_size"]
    cfg["rsi"]["generate_prompts_path"] = meta["rsi_prompts_path"]
    save_config(cfg, Path(out_dir) / "resolved_config.yaml")
    click.echo(json.dumps(meta, indent=2))
    click.echo(f"Ingest complete -> {out_dir}")


@main.command("data-audit")
@click.option("--source", "-s", required=True, help="Local corpus path, HTTPS text URL, or HF dataset")
@click.option("--text-column", default="text", show_default=True)
@click.option("--max-samples", type=click.IntRange(min=1), default=None)
@click.option("--min-doc-chars", type=click.IntRange(min=1), default=20)
@click.option("--max-duplicate-ratio", type=click.FloatRange(min=0.0, max=1.0), default=0.25)
@click.option("--json-out", default=None)
def data_audit_cmd(source: str, text_column: str, max_samples: int | None,
                   min_doc_chars: int, max_duplicate_ratio: float, json_out: str | None) -> None:
    """Audit corpus size, duplicates, and document-length quality."""
    from cogitron.data.audit import audit_texts
    from cogitron.data.ingest import load_texts_from_source
    report = audit_texts(load_texts_from_source(source, text_column=text_column, max_samples=max_samples),
                         min_doc_chars=min_doc_chars, max_duplicate_ratio=max_duplicate_ratio, source=source)
    rendered = json.dumps(report, indent=2)
    click.echo(rendered)
    if json_out:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(rendered + "\n", encoding="utf-8")
    if report["status"] == "fail":
        raise click.ClickException("Corpus audit failed; fix blockers before training.")


@main.command("train")
@click.option("--config", "-c", default="configs/default.yaml", show_default=True)
@click.option("--max-steps", type=int, default=None, help="Absolute step target")
@click.option("--new-steps", type=int, default=None, help="New steps on top of the resumed checkpoint")
@click.option("--batch-size", type=int, default=None)
@click.option("--lr", type=float, default=None)
@click.option("--device", default=None, help="auto|cpu|cuda|mps")
@click.option("--resume", default=None, help="Checkpoint path to resume")
@click.option("--output-dir", default=None)
def train_cmd(
    config: str,
    max_steps: int | None,
    new_steps: int | None,
    batch_size: int | None,
    lr: float | None,
    device: str | None,
    resume: str | None,
    output_dir: str | None,
) -> None:
    """Continue pretraining (resumes the latest checkpoint by default)."""
    from cogitron.train.pretrain import checkpoint_step, effective_resume, pretrain

    overrides: dict = {"train": {}}
    if max_steps is not None:
        overrides["train"]["max_steps"] = max_steps
    if batch_size is not None:
        overrides["train"]["batch_size"] = batch_size
    if lr is not None:
        overrides["train"]["learning_rate"] = lr
    if device is not None:
        overrides["train"]["device"] = device
    if resume is not None:
        overrides["train"]["resume"] = resume
    if output_dir is not None:
        overrides["train"]["output_dir"] = output_dir

    cfg = _cfg(config, overrides if overrides["train"] else None)
    # Prefer resolved config next to processed data if present
    resolved = Path(cfg["data"].get("processed_dir", "data/processed")) / "resolved_config.yaml"
    if resolved.exists() and config == "configs/default.yaml":
        cfg = deep_update(load_config(resolved), overrides if overrides["train"] else {})

    if new_steps is not None:
        cfg["train"]["max_steps"] = checkpoint_step(effective_resume(cfg["train"])) + max(
            1, new_steps
        )

    result = pretrain(cfg)
    click.echo(json.dumps(result, indent=2))


@main.command("rsi")
@click.option("--config", "-c", default="configs/default.yaml", show_default=True)
@click.option("--cycles", type=int, default=None)
@click.option("--device", default=None)
def rsi_cmd(config: str, cycles: int | None, device: str | None) -> None:
    """Run Recursive Self-Improvement: generate → filter → mix → continue train."""
    from cogitron.train.rsi import run_rsi

    overrides: dict = {}
    if cycles is not None:
        overrides["rsi"] = {"cycles": cycles}
    if device is not None:
        overrides.setdefault("train", {})["device"] = device
    cfg = _cfg(config, overrides or None)
    resolved = Path(cfg["data"].get("processed_dir", "data/processed")) / "resolved_config.yaml"
    if resolved.exists() and config == "configs/default.yaml":
        cfg = deep_update(load_config(resolved), overrides or {})
    result = run_rsi(cfg)
    click.echo(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))


@main.command("generate")
@click.option("--checkpoint", "-k", required=True, help="Path to .pt checkpoint")
@click.option("--prompt", "-p", required=True)
@click.option("--tokenizer-dir", default="data/processed/tokenizer", show_default=True)
@click.option("--max-new-tokens", type=click.IntRange(min=0), default=100)
@click.option("--min-new-tokens", type=click.IntRange(min=0), default=0, help="Do not stop before this many generated tokens")
@click.option("--stop-sequence", multiple=True, help="Text that ends generation when emitted; may be repeated")
@click.option("--temperature", type=float, default=1.0)
@click.option("--top-k", type=int, default=50, help="Keep only the top K logits; use 0 to disable")
@click.option("--top-p", type=click.FloatRange(min=0.0, max=1.0, min_open=True), default=1.0, show_default=True, help="Nucleus sampling probability threshold")
@click.option("--repetition-penalty", type=click.FloatRange(min=0.0, min_open=True), default=1.0, show_default=True, help="Penalize tokens already present in the context")
@click.option("--seed", type=int, default=None, help="Optional random seed for reproducible sampling")
@click.option("--device", default="auto")
@click.option("--stream", is_flag=True, help="Print generated text incrementally")
def generate_cmd(
    checkpoint: str,
    prompt: str,
    tokenizer_dir: str,
    max_new_tokens: int,
    min_new_tokens: int,
    stop_sequence: tuple[str, ...],
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    seed: int | None,
    device: str,
    stream: bool,
) -> None:
    """Generate text from a Cogitron checkpoint."""
    if stream:
        from cogitron.generate import stream_from_checkpoint
        for fragment in stream_from_checkpoint(
            checkpoint, prompt, tokenizer_dir=tokenizer_dir, max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens, stop_sequences=list(stop_sequence),
            temperature=temperature, top_k=top_k, top_p=top_p,
            repetition_penalty=repetition_penalty, seed=seed, device_name=device,
        ):
            click.echo(fragment, nl=False)
        click.echo()
        return
    from cogitron.generate import generate_from_checkpoint

    text = generate_from_checkpoint(
        checkpoint,
        prompt,
        tokenizer_dir=tokenizer_dir,
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        stop_sequences=list(stop_sequence),
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        seed=seed,
        device_name=device,
    )
    click.echo(text)


@main.command("benchmark")
@click.option("--checkpoint", "-k", required=True, help="Path to a native Cogitron checkpoint")
@click.option("--prompt", "-p", required=True)
@click.option("--tokenizer-dir", default="data/processed/tokenizer", show_default=True)
@click.option("--new-tokens", type=click.IntRange(min=1), default=64, show_default=True)
@click.option("--warmup", type=click.IntRange(min=0), default=2, show_default=True)
@click.option("--repeats", type=click.IntRange(min=1), default=3, show_default=True)
@click.option("--device", default="auto")
def benchmark_cmd(checkpoint: str, prompt: str, tokenizer_dir: str, new_tokens: int, warmup: int, repeats: int, device: str) -> None:
    """Benchmark generation latency, throughput, and peak device memory."""
    import torch
    from cogitron.data.tokenizer import CogitronTokenizer
    from cogitron.benchmark import benchmark_generation
    from cogitron.model.gpt import GPTModel
    from cogitron.utils import resolve_device

    target_device = resolve_device(device)
    checkpoint_data = torch.load(checkpoint, map_location=target_device, weights_only=False)
    model = GPTModel(checkpoint_data["model_cfg"])
    model.load_state_dict(checkpoint_data["model_state"])
    model.to(target_device).eval()
    tokenizer = CogitronTokenizer.load(tokenizer_dir)
    ids = tokenizer.encode(prompt, max_length=int(model.cfg["context_length"]))
    input_ids = torch.tensor([ids or [0]], dtype=torch.long, device=target_device)
    result = benchmark_generation(model, input_ids, max_new_tokens=new_tokens, context_size=int(model.cfg["context_length"]), warmup=warmup, repeats=repeats)
    click.echo(json.dumps(result, indent=2))


@main.command("evaluate")
@click.option("--checkpoint", "-k", required=True, help="Path to a native Cogitron checkpoint")
@click.option("--dataset", required=True, help="Processed validation dataset folder or JSONL file")
@click.option("--tokenizer-dir", default="data/processed/tokenizer", show_default=True)
@click.option("--batch-size", type=click.IntRange(min=1), default=8, show_default=True)
@click.option("--device", default="auto")
@click.option("--compare-checkpoint", multiple=True, help="Additional checkpoint(s) evaluated on the same data")
@click.option("--test-dataset", default=None, help="Optional held-out test dataset evaluated separately")
@click.option("--train-dataset", default=None, help="Optional training split for generalization-gap reporting")
@click.option("--max-loss-gap", type=click.FloatRange(min=0.0), default=0.5, show_default=True,
              help="Warn when held-out loss exceeds training loss by this amount")
def evaluate_cmd(checkpoint: str, dataset: str, tokenizer_dir: str, batch_size: int, device: str,
                 compare_checkpoint: tuple[str, ...], test_dataset: str | None,
                 train_dataset: str | None, max_loss_gap: float) -> None:
    """Measure validation loss/perplexity and optionally compare checkpoints."""
    import torch
    from torch.utils.data import DataLoader
    from cogitron.data.dataset import build_causal_dataset, collate_batch
    from cogitron.data.tokenizer import CogitronTokenizer
    from cogitron.evaluation import evaluate_perplexity, compare_evaluation_results, summarize_generalization
    from cogitron.model.gpt import GPTModel
    from cogitron.utils import resolve_device

    target_device = resolve_device(device)
    tokenizer = CogitronTokenizer.load(tokenizer_dir)
    reports = {}
    for checkpoint_path in (checkpoint, *compare_checkpoint):
        checkpoint_data = torch.load(checkpoint_path, map_location=target_device, weights_only=False)
        model = GPTModel(checkpoint_data["model_cfg"])
        model.load_state_dict(checkpoint_data["model_state"])
        model.to(target_device)
        dataset_obj = build_causal_dataset(dataset, tokenizer, int(model.cfg["context_length"]))
        loader = DataLoader(dataset_obj, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)
        reports[checkpoint_path] = evaluate_perplexity(model, loader, device=target_device)
        if test_dataset:
            test_obj = build_causal_dataset(test_dataset, tokenizer, int(model.cfg["context_length"]))
            test_loader = DataLoader(test_obj, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)
            reports[checkpoint_path + "::test"] = evaluate_perplexity(model, test_loader, device=target_device)
            del test_obj, test_loader
        if train_dataset and checkpoint_path == checkpoint:
            train_obj = build_causal_dataset(train_dataset, tokenizer, int(model.cfg["context_length"]))
            train_loader = DataLoader(train_obj, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)
            reports[checkpoint_path + "::train"] = evaluate_perplexity(model, train_loader, device=target_device)
            del train_obj, train_loader
        del model, checkpoint_data, dataset_obj, loader
        if target_device.type == "cuda":
            torch.cuda.empty_cache()
    output = {"validation": reports[checkpoint], "test": reports.get(checkpoint + "::test"),
              "train": reports.get(checkpoint + "::train")}
    if train_dataset:
        output["generalization"] = summarize_generalization(
            reports[checkpoint + "::train"], reports[checkpoint],
            reports.get(checkpoint + "::test"), max_loss_gap=max_loss_gap)
    if compare_checkpoint:
        output["comparisons"] = compare_evaluation_results(
            {k: v for k, v in reports.items()
             if not k.endswith("::test") and not k.endswith("::train")}, baseline=checkpoint)
    click.echo(json.dumps(output, indent=2))

@main.command("publish")
@click.option("--repo", "-r", required=True, help="Hugging Face model repo, e.g. teddyoas/Cogitron-LLM")
@click.option(
    "--checkpoint",
    "-k",
    default="checkpoints/pretrain/latest.pt",
    show_default=True,
    help="Checkpoint to publish",
)
@click.option("--tokenizer-dir", default="data/processed/tokenizer", show_default=True)
@click.option("--dataset", default=None, help="Training corpus, for the model card")
@click.option("--private", is_flag=True, help="Create a private model repo")
@click.option("--message", "-m", default=None, help="Commit message")
def publish_cmd(
    repo: str,
    checkpoint: str,
    tokenizer_dir: str,
    dataset: str | None,
    private: bool,
    message: str | None,
) -> None:
    """Export to Transformers format and publish to the Hugging Face Hub."""
    from cogitron.publish import publish_checkpoint

    result = publish_checkpoint(
        checkpoint,
        repo,
        private=private,
        message=message,
        tokenizer_dir=tokenizer_dir,
        dataset=dataset,
        log=click.echo,
    )
    click.echo(json.dumps(result, indent=2))


@main.command("info")
@click.option("--config", "-c", default="configs/default.yaml", show_default=True)
def info_cmd(config: str) -> None:
    """Show model size for the current config (no training)."""
    from cogitron.model.gpt import GPTModel
    from cogitron.model.params import estimate_resource_requirements
    from cogitron.utils import count_parameters

    cfg = load_config(config)
    model = GPTModel.from_config(cfg["model"])
    stats = count_parameters(model)
    click.echo(json.dumps({"model": cfg["model"], "parameters": stats,
                           "resources_fp32": estimate_resource_requirements(cfg["model"], dtype_bytes=4),
                           "resources_fp16_bf16": estimate_resource_requirements(cfg["model"], dtype_bytes=2)}, indent=2))


@main.command("evolve")
@click.option("--config", "-c", default="configs/default.yaml", show_default=True)
@click.option("--autonomous/--once", default=False, help="Full loop vs single grow-check")
@click.option("--max-generations", type=int, default=None)
def evolve_cmd(config: str, autonomous: bool, max_generations: int | None) -> None:
    """Grow model hyperparameters when learning improves (or run full autonomous loop)."""
    from cogitron.train.evolve import evolve_once, run_autonomous

    cfg = _cfg(config)
    if max_generations is not None:
        cfg.setdefault("evolve", {})["max_generations"] = max_generations
    path = Path(config)
    if autonomous:
        result = run_autonomous(cfg, config_path=path)
    else:
        result = evolve_once(cfg, config_path=Path("configs/live.yaml"))
    click.echo(json.dumps(result, indent=2, default=str))


@main.command("dashboard")
@click.option("--host", default=None)
@click.option("--port", type=int, default=None)
@click.option("--no-browser", is_flag=True, help="Do not auto-open the browser")
@click.option("--config", "-c", default="configs/default.yaml", show_default=True)
def dashboard_cmd(host: str | None, port: int | None, no_browser: bool, config: str) -> None:
    """Open the Cogitron control dashboard (ingest / pretrain / evolve / generate)."""
    from cogitron.dashboard.app import run_dashboard

    cfg = _cfg(config)
    dash = cfg.get("dashboard") or {}
    run_dashboard(
        host=host or dash.get("host", "127.0.0.1"),
        port=port or int(dash.get("port", 7860)),
        open_browser=False if no_browser else bool(dash.get("open_browser", True)),
        project_root=Path.cwd(),
    )


if __name__ == "__main__":
    main()
