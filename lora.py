import math
import torch
import torch.nn as nn
from pathlib import Path

class LoRALinear(nn.Module):
    """
    Wraps a frozen nn.Linear layer with trainable low-rank adapters A and B.
    """
    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 8,
        alpha: float = 8.0,
        dropout_rate: float = 0.0,
    ):
        super().__init__()

        # Obtain and freeze W_0
        self.base_layer = base_layer
        for param in self.base_layer.parameters():
            param.requires_grad = False

        self.r = r
        self.alpha = alpha

        # W_0 is (d x k) = (out_features x in_features)
        d = base_layer.out_features
        k = base_layer.in_features
        device = base_layer.weight.device

        if dropout_rate > 0.0:
            self.dropout = nn.Dropout(p=dropout_rate)
        else:
            self.dropout = nn.Identity()

        # A is (r x k), B is (d x r)
        self.A = nn.Parameter(torch.empty(r, k, dtype=torch.float32, device=device))
        self.B = nn.Parameter(torch.zeros(d, r, dtype=torch.float32, device=device))

        # Gaussian init: choose either fan-in scaled or fixed small std
        nn.init.normal_(self.A, mean=0.0, std=1.0 / math.sqrt(k))  # or std=0.02

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Computes h = W_0(x) + (alpha / r) * (dropout(x) @ A.T @ B.T)
        """
        base_out = self.base_layer(x)
        x_fp32 = self.dropout(x).to(self.A.dtype)
        
        # PyTorch weird math doing 
        #       x(BA)^T = x A^T B^T
        delta = (x_fp32 @ self.A.T @ self.B.T) * (self.alpha / self.r)

        return base_out + delta.to(base_out.dtype)

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        """
        Merges (alpha / r) * B @ A into base_layer.weight in-place and returns base_layer.
        """
        delta = (self.alpha / self.r) * (self.B @ self.A)
        W = self.base_layer.weight
        W.add_(delta.to(dtype=W.dtype, device=W.device))

        # return W_0 only, prevent double merging
        return self.base_layer

def inject_lora(model, target_modules, r, alpha, dropout_rate):
    """
    Replace nn.Linear layers in target_modules with LoRALinear
    """
    target_set = set(target_modules)
    
    # Freeze the base parameters
    for param in model.parameters():
        param.requires_grad = False

    # Recursively wrap matching nn.Linear children
    def _replace(module):
        for name, child in module.named_children():
            if isinstance(child, nn.Linear) and name in target_set:
                setattr(module, name, LoRALinear(child, r, alpha, dropout_rate))
            else:
                _replace(child)

    _replace(model)

    # save config info for reference
    model.lora_config = {
        "target_modules": list(target_modules),
        "r": r,
        "alpha": alpha,
        "dropout_rate": dropout_rate,
    }

    return model

def save_lora(model, path):
    """
    Save the LoRA adapters
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lora_weights = {}
    for module_name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            prefix = f"{module_name}." if module_name else ""
            lora_weights[f"{prefix}A"] = module.A.detach().cpu()
            lora_weights[f"{prefix}B"] = module.B.detach().cpu()

    if not lora_weights:
        raise RuntimeError("No LoRALinear layers found. Did you call inject_lora()?")

    payload = {
        "config": getattr(model, "lora_config", None),
        "state_dict": lora_weights,
    }
    torch.save(payload, path)
    return path


def load_lora(model, path):
    """
    Load saved LoRA adapters into model, injecting LoRALinear layers from saved
    config if the model does not already have them.
    """
    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = payload.get("config")
    state_dict = payload["state_dict"]

    has_lora = any(isinstance(m, LoRALinear) for m in model.modules())
    if not has_lora:
        if config is None:
            raise ValueError(
                "Model has no LoRALinear layers and checkpoint has no lora_config. "
                "Call inject_lora() first."
            )
        inject_lora(
            model,
            target_modules=config["target_modules"],
            r=config["r"],
            alpha=config["alpha"],
            dropout_rate=config["dropout_rate"],
        )

    expected_keys = set()
    for module_name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            prefix = f"{module_name}." if module_name else ""
            expected_keys.add(f"{prefix}A")
            expected_keys.add(f"{prefix}B")

    missing_keys = expected_keys - set(state_dict.keys())
    unexpected_keys = set(state_dict.keys()) - expected_keys
    if missing_keys or unexpected_keys:
        raise RuntimeError(
            f"LoRA state_dict mismatch. Missing: {sorted(missing_keys)}, "
            f"Unexpected: {sorted(unexpected_keys)}"
        )

    model.load_state_dict(state_dict, strict=False)
    return model


@torch.no_grad()
def merge_lora(model):
    """
    Merge all LoRALinear adapters into their base nn.Linear layers in-place
    and replace each LoRALinear with its merged nn.Linear.
    """
    if isinstance(model, LoRALinear):
        return model.merge()

    def _merge(module):
        for name, child in module.named_children():
            if isinstance(child, LoRALinear):
                setattr(module, name, child.merge())
            else:
                _merge(child)

    _merge(model)

    if hasattr(model, "lora_config"):
        delattr(model, "lora_config")

    return model
