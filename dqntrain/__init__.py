"""dqntrain: simple, resumable transformers + PEFT + TRL pipelines."""
from .config import Data, Load, LoRA, Train
from .env import env_report
from .pipeline import Sequential
from .stages import Custom, DPO, Eval, ExportGGUF, GRPO, Merge, Reward, SFT

__version__ = "0.3.2"

__all__ = [
    "Sequential",
    "SFT",
    "DPO",
    "GRPO",
    "Merge",
    "ExportGGUF",
    "Reward",
    "Eval",
    "Custom",
    "Data",
    "LoRA",
    "Train",
    "Load",
    "env_report",
    "__version__",
]
