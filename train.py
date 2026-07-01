"""Train the OCNN ExpLog model on precomputed mesh samples."""
import argparse
from dataclasses import asdict
from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

from config.global_config import global_config as cfg
from src.my_dataset import ExpLogDataModule
from src.pipeline import MyPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("out/train"))
    parser.add_argument("--epochs", type=int, default=cfg.epochs)
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--workers", type=int, default=cfg.num_workers)
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--weight-decay", type=float, default=cfg.weight_decay)
    parser.add_argument("--resume", type=str, help="Full training checkpoint")
    args = parser.parse_args()
    if not any((args.data / "train_data").glob("*.pt")):
        parser.error(f"No training files under {args.data / 'train_data'}")
    cfg.data_folder = str(args.data)
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.num_workers = args.workers
    cfg.weight_decay = args.weight_decay
    pl.seed_everything(0, workers=True)
    torch.set_float32_matmul_precision("high")
    logger = CSVLogger(str(args.output), name="explog")
    logger.log_hyperparams(asdict(cfg))
    trainer = pl.Trainer(
        max_epochs=cfg.epochs, devices=args.devices,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        strategy="ddp" if args.devices > 1 else "auto",
        logger=logger, log_every_n_steps=5, inference_mode=False,
        check_val_every_n_epoch=min(10, cfg.epochs),
        limit_val_batches=1.0 if (args.data / "val_data").is_dir() else 0,
        callbacks=[ModelCheckpoint(save_last=True, every_n_epochs=10, save_top_k=-1)],
    )
    trainer.fit(MyPipeline(), datamodule=ExpLogDataModule(), ckpt_path=args.resume)


if __name__ == "__main__":
    main()
