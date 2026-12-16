import pytest

from lora_layers.configs import REGISTRY, get_config, lora_param_count

# Trainable-parameter budgets (millions, 2 decimals).
EXPECTED_M = {
    "mat_gate_r8": 1.11,
    "mat_up_r8": 1.11,
    "mat_down_r8": 1.11,
    "mat_q_r26": 1.12,
    "mat_o_r26": 1.12,
    "mat_k_r45": 1.11,
    "mat_v_r45": 1.11,
    "grp_mlp_r3": 1.24,
    "grp_attn_r9": 1.22,
    "alloc_all_r2": 1.10,
}


@pytest.mark.parametrize("name,millions", EXPECTED_M.items())
def test_budgets_match_table1(name, millions):
    c = REGISTRY[name]
    assert round(lora_param_count(c.target_modules, c.rank, c.layers) / 1e6, 2) == millions


@pytest.mark.parametrize("b", range(6))
def test_depth_blocks(b):
    c = REGISTRY[f"depth_b{b}"]
    assert c.layers == tuple(range(4 * b, 4 * b + 4))
    assert round(lora_param_count(c.target_modules, c.rank, c.layers) / 1e6, 2) == 0.73


def test_alloc_best_matches_alloc_all():
    c = get_config("alloc_best_r6", (1, 4))
    assert c.layers == (4, 5, 6, 7, 16, 17, 18, 19)
    a = REGISTRY["alloc_all_r2"]
    assert lora_param_count(c.target_modules, c.rank, c.layers) == lora_param_count(
        a.target_modules, a.rank, a.layers
    )


def test_alloc_best_requires_blocks():
    with pytest.raises(ValueError):
        get_config("alloc_best_r6")


def test_nineteen_trained_configs():
    assert sum(c.kind != "fewshot" for c in REGISTRY.values()) == 19
