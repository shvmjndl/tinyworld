"""Training metrics: JSON history + loss/LR plots."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class MetricsLogger:
    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.output_dir / "history.json"
        self.plot_path = self.output_dir / "loss_curve.png"
        self.records: list[dict] = []
        self._load_existing()

    def _load_existing(self) -> None:
        if self.history_path.exists():
            with open(self.history_path) as f:
                data = json.load(f)
            self.records = data.get("epochs", [])

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        lr: float,
    ) -> None:
        self.records.append(
            {
                "epoch": epoch,
                "train_mse": train_loss,
                "val_mse": val_loss,
                "lr": lr,
            }
        )
        self._save_json()
        self._save_plot()

    def _save_json(self) -> None:
        payload = {
            "epochs": self.records,
            "best_val_mse": min((r["val_mse"] for r in self.records), default=None),
        }
        with open(self.history_path, "w") as f:
            json.dump(payload, f, indent=2)

    def _save_plot(self) -> None:
        if not self.records:
            return

        epochs = [r["epoch"] for r in self.records]
        train = [r["train_mse"] for r in self.records]
        val = [r["val_mse"] for r in self.records]
        lrs = [r["lr"] for r in self.records]

        fig, (ax_loss, ax_lr) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

        ax_loss.plot(epochs, train, "o-", label="train MSE", color="#2563eb")
        ax_loss.plot(epochs, val, "s-", label="val MSE", color="#dc2626")
        ax_loss.set_ylabel("MSE (latent)")
        ax_loss.legend(loc="upper right")
        ax_loss.grid(True, alpha=0.3)
        ax_loss.set_title("Training metrics")

        ax_lr.plot(epochs, lrs, "^-", label="learning rate", color="#16a34a")
        ax_lr.set_xlabel("epoch")
        ax_lr.set_ylabel("LR")
        ax_lr.legend(loc="upper right")
        ax_lr.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(self.plot_path, dpi=120)
        plt.close(fig)

    @property
    def best_val_mse(self) -> float | None:
        if not self.records:
            return None
        return min(r["val_mse"] for r in self.records)
