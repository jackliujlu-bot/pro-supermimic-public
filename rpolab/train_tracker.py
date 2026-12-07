"""SuperMimic training for RPO: supermimic/scripts/train.py with the RPO tasks registered.

  CUDA_VISIBLE_DEVICES=0 python -m rpolab.train_tracker SuperMimic-GenCoord-RPO --num-envs 4096 \
      --motion-file data/rpo_pack_main --runner.actor-obs proprio --runner.history-length 10
"""
import rpolab.tasks  # noqa: F401
import rpolab.no_wandb_upload  # noqa: E402,F401  (offline: no checkpoint upload, it hangs)
from supermimic.scripts.train import main

if __name__ == "__main__":
  main()
