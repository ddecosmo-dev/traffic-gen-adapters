"""Train the diffusion infiller from the deterministic baseline.

Run with the Python environment that runs TrafficDiffuser:

    python -m infill.train_diffusion \
        --td_repo /path/to/TrafficDiffuser \
        --baseline_ckpt /path/to/baseline.ckpt \
        --root /path/to/data \
        --output_dir /path/to/runs/diffusion

The data root must contain ``train/processed`` and ``val/processed``.  Running
the same command again resumes from the newest readable epoch checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import torch


def write_json(path: Path, value) -> None:
    """Atomically replace a JSON file."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    os.replace(temporary, path)


def completed_epochs(path: Path) -> int:
    return int(re.fullmatch(r"epoch=(\d+)\.ckpt", path.name).group(1))


def epoch_checkpoints(folder: Path):
    return [
        path for path in folder.glob("epoch=*.ckpt")
        if re.fullmatch(r"epoch=\d+\.ckpt", path.name)]


def newest_readable_checkpoint(folder: Path):
    """Return the newest loadable checkpoint and its contents."""
    candidates = sorted(epoch_checkpoints(folder), key=completed_epochs, reverse=True)
    for path in candidates:
        try:
            return path, torch.load(path, map_location="cpu", weights_only=False)
        except Exception as error:
            print(f"Skipping unreadable {path.name}: {type(error).__name__}", flush=True)
    return None, None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--td_repo", default=None, help="Patched TrafficDiffuser clone")
    parser.add_argument("--baseline_ckpt", required=True)
    parser.add_argument("--root", required=True, help="Data root with train/ and val/")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--sigma", type=float, nargs=2, default=[8.5, 4.0],
                        help="Prior scale in metres along/across the heading")
    parser.add_argument("--diffusion_steps", type=int, default=1000,
                        help="Number of steps in the training noise schedule")
    parser.add_argument("--num_samples", type=int, default=8,
                        help="Joint samples per scene during validation")
    parser.add_argument("--sample_steps", type=int, default=20,
                        help="DDIM network evaluations per validation sample")
    parser.add_argument("--eta", type=float, default=0.0,
                        help="DDIM stochasticity from 0 (deterministic) to 1")
    parser.add_argument("--val_sample_every", type=int, default=1,
                        help="Sample every N validation epochs; 0 disables sampling")
    parser.add_argument("--keep_every", type=int, default=5,
                        help="Keep every Nth checkpoint plus the newest two")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--accelerator", default="auto")
    parser.add_argument("--limit_train_batches", type=float, default=1.0)
    parser.add_argument("--limit_val_batches", type=float, default=1.0)
    parser.add_argument("--stop_after_epoch", type=int, default=None)
    return parser


FIXED_SETTINGS = (
    "max_epochs", "batch_size", "lr", "weight_decay", "sigma",
    "diffusion_steps", "sample_steps", "eta", "seed", "limit_train_batches")


def main() -> None:
    args = build_parser().parse_args()
    if args.diffusion_steps < 1:
        raise SystemExit("--diffusion_steps must be positive")
    if not 1 <= args.sample_steps <= args.diffusion_steps:
        raise SystemExit("--sample_steps must be between 1 and --diffusion_steps")
    if not 0.0 <= args.eta <= 1.0:
        raise SystemExit("--eta must be between 0 and 1")

    import infill
    infill.use_trafficdiffuser(args.td_repo)
    os.environ["MPLBACKEND"] = "Agg"
    import pytorch_lightning as pl
    from datamodules import ArgoverseV2DataModule
    from pytorch_lightning.callbacks import Callback
    from pytorch_lightning.loggers import CSVLogger

    from infill.diffusion import DiffusionInfiller

    output = Path(args.output_dir).resolve()
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    history_file = output / "history.json"
    info_file = output / "run_info.json"

    settings = {name: getattr(args, name) for name in FIXED_SETTINGS}
    resume_path, resume = newest_readable_checkpoint(checkpoints)
    epochs_done = completed_epochs(resume_path) if resume_path else 0
    history = []
    if resume_path:
        saved = resume.get("run_settings")
        if saved != settings:
            raise SystemExit(
                f"{output} contains a run with different settings:\n"
                f"  saved {saved}\n  now   {settings}\n"
                "Use the saved settings or choose another --output_dir.")
        if history_file.is_file():
            history = [
                row for row in json.loads(history_file.read_text())
                if row["epoch"] <= epochs_done]
        del resume
        print(
            f"Continuing from {resume_path.name}: "
            f"{epochs_done} of {args.max_epochs} epochs done.", flush=True)
    else:
        print("Starting from the deterministic baseline.", flush=True)
    if epochs_done >= args.max_epochs:
        print(f"Training already finished. Final checkpoint: {resume_path}")
        return

    pl.seed_everything(args.seed + epochs_done, workers=True)
    model = DiffusionInfiller.from_baseline(
        args.baseline_ckpt,
        sigma=tuple(args.sigma),
        lr=args.lr,
        weight_decay=args.weight_decay,
        diffusion_steps=args.diffusion_steps,
        num_samples=args.num_samples,
        sample_steps=args.sample_steps,
        val_sample_every=args.val_sample_every,
        eta=args.eta,
    )
    datamodule = ArgoverseV2DataModule(
        root=os.path.abspath(args.root),
        train_batch_size=args.batch_size,
        val_batch_size=args.batch_size,
        test_batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    session_started = time.time()
    sessions = (
        json.loads(info_file.read_text()).get("sessions", [])
        if info_file.is_file() else [])
    sessions.append({
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "from_epoch": epochs_done,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    })

    class EpochRecorder(Callback):
        """Write an epoch checkpoint, metric history, and run metadata."""

        def on_train_start(self, trainer, pl_module):
            self.write_info(trainer, "running", epochs_done)

        def on_train_epoch_start(self, trainer, pl_module):
            self.started = time.time()
            sessions[-1]["seconds"] = round(time.time() - session_started, 1)

        def on_save_checkpoint(self, trainer, pl_module, checkpoint):
            checkpoint["run_settings"] = settings

        def on_train_epoch_end(self, trainer, pl_module):
            if trainer.sanity_checking:
                return
            done = trainer.current_epoch + 1
            seconds = round(time.time() - self.started, 1)
            metrics = {
                name: float(value)
                for name, value in trainer.callback_metrics.items()
                if name.endswith("_epoch") or name.startswith("val_")}
            sampled = bool(pl_module._val_totals and pl_module._val_totals["vehicles"])
            if not sampled:
                metrics = {
                    name: value for name, value in metrics.items()
                    if not name.endswith("ADE") and name != "val_spread"}
            row = {
                "epoch": done, "global_step": trainer.global_step,
                "seconds": seconds, **metrics}
            history[:] = [old for old in history if old["epoch"] < done] + [row]

            path = checkpoints / f"epoch={done:02d}.ckpt"
            temporary = path.with_suffix(".tmp")
            trainer.save_checkpoint(temporary)
            os.replace(temporary, path)
            write_json(history_file, history)
            self.write_info(trainer, "running", done)

            for old in epoch_checkpoints(checkpoints):
                number = completed_epochs(old)
                keep = number > done - 2 or (
                    args.keep_every > 0 and number % args.keep_every == 0)
                if not keep:
                    old.unlink(missing_ok=True)
            shown = ", ".join(
                f"{name} {value:.4f}" for name, value in sorted(metrics.items()))
            print(
                f"[epoch {done}/{trainer.max_epochs}, {seconds / 60:.1f} min, "
                f"step {trainer.global_step}] {shown}", flush=True)
            if args.stop_after_epoch is not None and done >= args.stop_after_epoch:
                trainer.should_stop = True

        def write_info(self, trainer, status, done):
            sessions[-1].update(
                seconds=round(time.time() - session_started, 1), to_epoch=done)
            newest = checkpoints / f"epoch={done:02d}.ckpt" if done else None
            write_json(info_file, {
                "model": "diffusion infiller on the shared backbone",
                "status": status,
                "epochs_completed": done,
                "max_epochs": args.max_epochs,
                "global_step": trainer.global_step,
                "newest_checkpoint": str(newest) if newest else None,
                "final_checkpoint": (
                    str(newest) if newest and done >= args.max_epochs else None),
                "baseline_checkpoint": str(args.baseline_ckpt),
                "num_train_scenarios": len(datamodule.train_dataset),
                "num_val_scenarios": len(datamodule.val_dataset),
                "trainable_parameters": sum(
                    parameter.numel() for parameter in parameters
                    if parameter.requires_grad),
                "train_seconds_all_sessions": round(
                    sum(session.get("seconds", 0) for session in sessions), 1),
                "sessions": sessions,
                "args": vars(args),
            })

    parameters = list(model.parameters())
    recorder = EpochRecorder()
    trainer = pl.Trainer(
        accelerator=args.accelerator,
        devices=1,
        max_epochs=args.max_epochs,
        callbacks=[recorder],
        logger=CSVLogger(str(output), name="logs"),
        enable_checkpointing=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        gradient_clip_val=1,
        check_val_every_n_epoch=1,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
    )
    trainer.fit(
        model, datamodule,
        ckpt_path=str(resume_path) if resume_path else None,
        weights_only=False if resume_path else None,
    )

    done = trainer.current_epoch
    recorder.write_info(
        trainer, "finished" if done >= args.max_epochs else "stopped", done)
    print(
        f"{done}/{args.max_epochs} epochs done. Newest checkpoint: "
        f"{checkpoints / f'epoch={done:02d}.ckpt'}", flush=True)


if __name__ == "__main__":
    main()
