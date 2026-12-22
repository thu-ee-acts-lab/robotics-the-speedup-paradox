"""Import support for standalone network definitions without the LeRobot stack."""

from enum import Enum
import importlib.util
import sys
from types import ModuleType, SimpleNamespace

import torch


def _install_transformers_compat_shims():
    """Backfill tiny transformers >=4.53 import symbols when running on 4.51.x."""
    import transformers.utils as tf_utils

    if not hasattr(tf_utils, "auto_docstring"):

        def _auto_docstring(*args, **kwargs):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]

            def _decorator(obj):
                return obj

            return _decorator

        tf_utils.auto_docstring = _auto_docstring

    if (
        "transformers.masking_utils" not in sys.modules
        and importlib.util.find_spec("transformers.masking_utils") is None
    ):
        mod = ModuleType("transformers.masking_utils")
        mod.create_causal_mask = lambda *a, **kw: None
        sys.modules["transformers.masking_utils"] = mod

    if (
        "transformers.modeling_layers" not in sys.modules
        and importlib.util.find_spec("transformers.modeling_layers") is None
    ):
        mod = ModuleType("transformers.modeling_layers")

        class GradientCheckpointingLayer(torch.nn.Module):
            gradient_checkpointing = False

        mod.GradientCheckpointingLayer = GradientCheckpointingLayer
        sys.modules["transformers.modeling_layers"] = mod


def install_lerobot_stubs_if_missing():
    """Allow importing owned PI05Pytorch / DynamicVLA on bare devices without lerobot."""
    _install_transformers_compat_shims()
    if "lerobot" in sys.modules or importlib.util.find_spec("lerobot") is not None:
        return

    def _register(name: str, attrs: dict | None = None):
        mod = sys.modules.get(name)
        if mod is None:
            mod = ModuleType(name)
            mod.__path__ = []
            sys.modules[name] = mod
        if attrs:
            for k, v in attrs.items():
                setattr(mod, k, v)
        return mod

    for pkg in (
        "lerobot",
        "lerobot.constants",
        "lerobot.utils",
        "lerobot.utils.utils",
        "lerobot.configs",
        "lerobot.configs.types",
        "lerobot.optim",
        "lerobot.optim.optimizers",
        "lerobot.optim.schedulers",
        "lerobot.policies",
        "lerobot.policies.pi05",
        "lerobot.policies.normalize",
        "lerobot.policies.utils",
    ):
        _register(pkg)

    _register(
        "lerobot.constants",
        {"ACTION": "action", "OBS_STATE": "observation.state"},
    )
    _register("lerobot.utils.utils", {"get_safe_dtype": lambda d, _dev: d})
    _register("lerobot.policies.utils", {"populate_queues": lambda *a, **kw: None})

    class _PreTrainedConfig:
        @classmethod
        def register_subclass(cls, _name):
            def _dec(sub):
                return sub

            return _dec

        def __post_init__(self):
            pass

    class _FeatureType(Enum):
        VISUAL = "VISUAL"
        STATE = "STATE"
        ACTION = "ACTION"

    class _NormalizationMode(Enum):
        IDENTITY = "IDENTITY"
        MEAN_STD = "MEAN_STD"

    _register("lerobot.utils.import_utils", {"_transformers_available": True})
    _register("lerobot.configs.policies", {"PreTrainedConfig": _PreTrainedConfig})
    _register(
        "lerobot.configs.types",
        {
            "FeatureType": _FeatureType,
            "NormalizationMode": _NormalizationMode,
            "PolicyFeature": SimpleNamespace,
        },
    )
    _register("lerobot.optim.optimizers", {"AdamWConfig": SimpleNamespace})
    _register(
        "lerobot.optim.schedulers",
        {"CosineDecayWithWarmupSchedulerConfig": SimpleNamespace},
    )
    _register("lerobot.policies.pi05.configuration_pi05", {"PI05Config": object})
    _register(
        "lerobot.policies.normalize",
        {"Normalize": torch.nn.Identity, "Unnormalize": torch.nn.Identity},
    )
    _register(
        "lerobot.policies.pretrained",
        {"PreTrainedPolicy": torch.nn.Module, "T": object},
    )
    _register(
        "lerobot.utils.constants",
        {
            "ACTION": "action",
            "OBS_LANGUAGE_ATTENTION_MASK": "observation.language.attention_mask",
            "OBS_LANGUAGE_TOKENS": "observation.language.tokens",
            "OPENPI_ATTENTION_MASK_VALUE": -2.3819763e38,
        },
    )
