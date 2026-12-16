"""Display labels for algorithms, envs, metrics and env variants.

A name missing from a map falls back to its raw value, so new algorithms/envs/metrics never crash.
"""
import pandas as pd

ALGO_LABELS = {
    "FIAC": r"FIAC $z_t=(s_t, a_t, \dots, s_{t+20}, a_{t+20})$",
    "FIAC_scalar_z": "FIAC: $z_t=r_T$",
    "FIAC_scalar_masked": "FIAC: $z_{t>0}=r_T$",
    "A2C": "A2C",
    "V_TD_AC": "V-TD-AC",
    "Q_TD_AC": "Q-TD-AC",
}

METRIC_LABELS = {
    "mean_discounted_episode_return": "Expected return",
    "eval/mean_discounted_episode_return": "Expected return (eval)",
    "mean_episode_return": "Episode return",
    "eval/mean_episode_return": "Episode return (eval)",
}

ENV_LABELS = {
    "CartPole-v1": "CartPole",
    "NoisyCartPole-v1": "Noisy CartPole",
    "FrozenLake-v1": "FrozenLake",
    "NoisyFrozenLake-v1": "Noisy FrozenLake",
    "bsuite/UmbrellaChain-v0": "UmbrellaChain",
}

# Variant fields whose value reads on its own in a panel title ("FrozenLake 8x8"); any other
# field is shown as "field=value" ("noise_std=0.5").
BARE_VALUE_FIELDS = {"env", "map_name"}


def algo_label(name):
    return ALGO_LABELS.get(name, str(name))


def metric_label(name):
    return METRIC_LABELS.get(name, str(name))


def env_label(name):
    return ENV_LABELS.get(name, str(name))


def variant_title(variant_fields, key):
    """Panel title for one env variant, e.g. ("env", "map_name") x ("FrozenLake-v1", "8x8")
    -> "FrozenLake 8x8". A null field (variant not setting it) is left out.
    """
    parts = []
    for field, value in zip(variant_fields, key):
        if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
            continue
        if field == "env":
            parts.append(env_label(value))
        elif field in BARE_VALUE_FIELDS:
            parts.append(str(value))
        else:
            parts.append(f"{field}={value}")
    return " ".join(parts)
