"""Model constants and the registry of experiment configurations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

MODEL_ID = "Qwen/Qwen2.5-0.5B"
DATASETS = ("gsm8k", "addition")  # files are data/<dataset>_{train,test}.jsonl
NUM_LAYERS = 24
HIDDEN = 896
INTERMEDIATE = 4864
KV_DIM = 128  # 2 KV heads x 64 head dim (grouped-query attention)
LORA_ALPHA = 32
BLOCK_SIZE = 4
NUM_BLOCKS = NUM_LAYERS // BLOCK_SIZE

# (d_in, d_out) of every adapted linear map in one decoder layer.
MATRIX_SHAPES: dict[str, tuple[int, int]] = {
    "q_proj": (HIDDEN, HIDDEN),
    "k_proj": (HIDDEN, KV_DIM),
    "v_proj": (HIDDEN, KV_DIM),
    "o_proj": (HIDDEN, HIDDEN),
    "gate_proj": (HIDDEN, INTERMEDIATE),
    "up_proj": (HIDDEN, INTERMEDIATE),
    "down_proj": (INTERMEDIATE, HIDDEN),
}
ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
ALL = ATTN + MLP

Kind = Literal["lora", "full", "fewshot"]
LrGroup = Literal["lora", "full", "none"]


@dataclass(frozen=True)
class RunConfig:
    """One experimental configuration.

    Attributes:
        name: Unique configuration name.
        kind: "lora", "full" (full fine-tuning) or "fewshot" (no training).
        experiment: Experiment group, used for plots and tables.
        target_modules: Matrix types that get a LoRA adapter.
        layers: Layer indices that get adapters; None means all layers.
        rank: LoRA rank.
        lr_group: Which tuned learning rate the config uses.
        needs_blocks: True if the layers are chosen at run time (allocation run).
    """

    name: str
    kind: Kind
    experiment: str
    target_modules: tuple[str, ...] = ()
    layers: tuple[int, ...] | None = None
    rank: int = 0
    lr_group: LrGroup = "lora"
    needs_blocks: bool = False
    extra: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict of the configuration."""
        d = asdict(self)
        d["target_modules"] = list(self.target_modules)
        d["layers"] = list(self.layers) if self.layers is not None else None
        return d


def block_layers(block: int) -> tuple[int, ...]:
    """Return the layer indices of a 4-layer block.

    Args:
        block: Block index in [0, NUM_BLOCKS).

    Returns:
        Tuple of the four layer indices.
    """
    if not 0 <= block < NUM_BLOCKS:
        raise ValueError(f"block must be in [0, {NUM_BLOCKS}), got {block}")
    return tuple(range(block * BLOCK_SIZE, (block + 1) * BLOCK_SIZE))


def blocks_to_layers(blocks: tuple[int, ...]) -> tuple[int, ...]:
    """Return the sorted layer indices covered by several blocks.

    Args:
        blocks: Block indices.

    Returns:
        Sorted tuple of layer indices.
    """
    return tuple(sorted(layer for b in blocks for layer in block_layers(b)))


def lora_param_count(
    target_modules: tuple[str, ...], rank: int, layers: tuple[int, ...] | None
) -> int:
    """Count trainable LoRA parameters analytically: r * (d_in + d_out) per matrix.

    Args:
        target_modules: Adapted matrix types.
        rank: LoRA rank.
        layers: Adapted layers, None for all.

    Returns:
        Number of trainable parameters.
    """
    n_layers = NUM_LAYERS if layers is None else len(layers)
    per_layer = sum(sum(MATRIX_SHAPES[m]) for m in target_modules)
    return rank * per_layer * n_layers


def _build_registry() -> dict[str, RunConfig]:
    cfgs: list[RunConfig] = [
        RunConfig("base_8shot", "fewshot", "baseline", lr_group="none"),
        RunConfig("full_ft", "full", "baseline", lr_group="full"),
        RunConfig("lora_all_r8", "lora", "baseline", ALL, None, 8),
    ]
    # (a) one matrix type, all layers, parameter-matched ranks.
    single_ranks = {
        "q_proj": 26,
        "k_proj": 45,
        "v_proj": 45,
        "o_proj": 26,
        "gate_proj": 8,
        "up_proj": 8,
        "down_proj": 8,
    }
    for m, r in single_ranks.items():
        short = m.removesuffix("_proj")
        cfgs.append(RunConfig(f"mat_{short}_r{r}", "lora", "a_matrix", (m,), None, r))
    # (a) groups.
    cfgs.append(RunConfig("grp_mlp_r3", "lora", "a_group", MLP, None, 3))
    cfgs.append(RunConfig("grp_attn_r9", "lora", "a_group", ATTN, None, 9))
    # (b) depth: all 7 matrices in one 4-layer block at rank 8.
    for b in range(NUM_BLOCKS):
        cfgs.append(RunConfig(f"depth_b{b}", "lora", "b_depth", ALL, block_layers(b), 8))
    # (c) allocation at 1.10M parameters.
    cfgs.append(RunConfig("alloc_all_r2", "lora", "c_alloc", ALL, None, 2))
    cfgs.append(RunConfig("alloc_best_r6", "lora", "c_alloc", ALL, None, 6, needs_blocks=True))
    return {c.name: c for c in cfgs}


REGISTRY: dict[str, RunConfig] = _build_registry()


def get_config(name: str, blocks: tuple[int, ...] | None = None) -> RunConfig:
    """Look up a configuration, filling in run-time blocks for the allocation run.

    Args:
        name: Configuration name from REGISTRY.
        blocks: Block indices for configs with needs_blocks=True.

    Returns:
        The resolved RunConfig.
    """
    if name not in REGISTRY:
        raise KeyError(f"unknown config {name!r}; choose from {sorted(REGISTRY)}")
    cfg = REGISTRY[name]
    if cfg.needs_blocks:
        if not blocks:
            raise ValueError(f"config {name} needs --blocks")
        return RunConfig(
            cfg.name,
            cfg.kind,
            cfg.experiment,
            cfg.target_modules,
            blocks_to_layers(blocks),
            cfg.rank,
            cfg.lr_group,
            False,
            {"blocks": ",".join(str(b) for b in sorted(blocks))},
        )
    if blocks:
        raise ValueError(f"config {name} does not take --blocks")
    return cfg


def run_id(name: str, lr: float | None, seed: int, blocks: tuple[int, ...] | None = None) -> str:
    """Return the directory name of a run.

    Args:
        name: Configuration name.
        lr: Learning rate (None for runs without training).
        seed: Random seed.
        blocks: Blocks of an allocation run.

    Returns:
        Run identifier such as "depth_b2__lr0.0003__s0".
    """
    parts = [name]
    if blocks:
        parts.append("blk" + "-".join(str(b) for b in sorted(blocks)))
    parts.append(f"lr{lr:g}" if lr is not None else "lrNA")
    parts.append(f"s{seed}")
    return "__".join(parts)
