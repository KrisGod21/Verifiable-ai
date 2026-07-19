"""attacks/__init__.py

Attack factory.
"""
from typing import Any, Dict
from attacks.base import BaseAttack


def get_attack(attack_name: str, **kwargs: Any) -> BaseAttack:
    """
    Factory function to instantiate an attack by name.

    Parameters
    ----------
    attack_name : str
        One of: "label_flip", "model_replacement", "constrain_scale", "adaptive_stealth", "none"
    **kwargs
        Attack-specific parameters.

    Returns
    -------
    BaseAttack or None
    """
    name = attack_name.lower().strip()

    if name == "none" or name == "no_attack":
        return NoAttack()
    elif name == "label_flip":
        from attacks.label_flip import LabelFlipAttack
        return LabelFlipAttack(**kwargs)
    elif name in ("model_replacement", "scaled_update"):
        from attacks.model_replacement import ModelReplacementAttack
        return ModelReplacementAttack(**kwargs)
    elif name in ("constrain_scale", "constrain_and_scale"):
        from attacks.constrain_scale import ConstrainAndScaleAttack
        return ConstrainAndScaleAttack(**kwargs)
    elif name in ("adaptive_stealth", "adaptive"):
        from attacks.adaptive_stealth import AdaptiveStealthAttack
        return AdaptiveStealthAttack(**kwargs)
    else:
        raise ValueError(f"Unknown attack: {attack_name!r}")


class NoAttack(BaseAttack):
    """No-op attack. Used for honest-only baselines."""

    def apply(self, delta_w, global_model, context):
        return delta_w
