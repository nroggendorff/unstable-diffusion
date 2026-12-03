import glob
import os
from typing import Any

import torch
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file


def save_lora(model, path, segment):
    state_dict = get_peft_model_state_dict(model)
    converted = {
        k.replace("base_model.model.", "unet."): v for k, v in state_dict.items()
    }

    os.makedirs(path, exist_ok=True)
    save_file(converted, os.path.join(path, f"{segment}.safetensors"))


def load_lora(model, path, segment) -> int:
    state = load_file(os.path.join(path, f"{segment}.safetensors"))
    converted = {
        "base_model.model." + k.removeprefix("unet."): v for k, v in state.items()
    }
    result: Any = set_peft_model_state_dict(model, converted)
    missing = [k for k in result.missing_keys if "lora_" in k]
    if result.unexpected_keys or missing:
        raise RuntimeError(
            f"{segment}.safetensors in {path} does not match the model: "
            f"{len(result.unexpected_keys)} unexpected keys, {len(missing)} LoRA keys "
            f"missing (first: {(result.unexpected_keys + missing)[0]})"
        )
    return len(converted)


def optim_path(path: str, name: str) -> str:
    return os.path.join(path, f"{name}.optim.pt")


def save_optim(path: str, name: str, step: int, **states) -> str:
    os.makedirs(path, exist_ok=True)
    target = optim_path(path, name)
    staging = target + ".tmp"
    torch.save(dict(step=step, **states), staging)
    os.replace(staging, target)
    return target


def prune_optim(root: str, name: str, keep: str) -> list[str]:
    removed = []
    pattern = os.path.join(glob.escape(root), "step*", f"{name}.optim.pt")
    for found in glob.glob(pattern):
        if os.path.abspath(found) != os.path.abspath(keep):
            os.remove(found)
            removed.append(found)
    return removed


def load_optim(path: str, name: str, step: int, map_location) -> dict | None:
    target = optim_path(path, name)
    if not os.path.isfile(target):
        return None
    state = torch.load(target, map_location=map_location, weights_only=True)
    if state.get("step") != step:
        raise ValueError(
            f"{target} holds the optimizer state after step {state.get('step')}, "
            f"not {step}"
        )
    return state
