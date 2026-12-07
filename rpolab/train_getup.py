"""Train RPO get-up / settle policies with mjlab's RSL-RL PPO (same CLI as mjlab/scripts/train.py).

  CUDA_VISIBLE_DEVICES=0 python -m rpolab.train_getup RPO-Settle --env.scene.num-envs 4096
"""
import rpolab.getup  # noqa: F401  (registers RPO-Getup*, RPO-Settle)
from mjlab.scripts.train import main

if __name__ == "__main__":
  main()
