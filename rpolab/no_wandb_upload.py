"""Disable SuperMimic checkpoint uploads to W&B for offline training.

supermimic_runner calls log_model_artifact on every save; it runs wandb.Api() (network) even with
WANDB_MODE=offline. With api.wandb.ai unreachable (SSLError) that call retries forever and the next
save blocks on it: training hung silently on 2026-12-02. Checkpoints stay on disk as before.
"""
import os

from supermimic.runners import supermimic_runner as _R


def _skip(files, *a, **kw):
  return None


if os.environ.get("WANDB_MODE", "offline") != "online":
  _R.log_model_artifact = _skip
