"""Load the frozen HeartLang models without changing their source modules."""
from pathlib import Path
import sys

from weights import HEARTLANG, load_checkpoint

sys.path.insert(0, str(HEARTLANG))


def load_backbone(checkpoint_path, device="cpu"):
    import torch
    from modeling_finetune import HeartLang_finetune_base

    saved = load_checkpoint(checkpoint_path)
    state = saved["model"]
    prefixed = {key if key.startswith("backbone.") else "backbone." + key: tensor
                for key, tensor in state.items()}
    torch.manual_seed(0)
    classifier = HeartLang_finetune_base(num_classes=5)
    classifier.backbone.lm_head = torch.nn.Identity()
    expected = classifier.backbone.state_dict()
    selected = {key.removeprefix("backbone."): tensor for key, tensor in prefixed.items()
                if not key.startswith("backbone.lm_head.")}
    result = classifier.backbone.load_state_dict(selected, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"Strict backbone load failed: {result}")
    verified = 0
    for key, tensor in classifier.backbone.state_dict().items():
        if not torch.equal(tensor, prefixed["backbone." + key]):
            raise RuntimeError(f"Loaded backbone tensor differs: {key}")
        verified += 1
    if len(classifier.backbone.transformer.layers) != 12 or classifier.backbone.cls_token.numel() != 768:
        raise RuntimeError("Unexpected backbone width or depth")
    if any(layer[0].heads != 8 for layer in classifier.backbone.transformer.layers):
        raise RuntimeError("Unexpected backbone attention head count")
    model = classifier.backbone.requires_grad_(False).to(device).eval()
    return model, {"strict": True, "verified_tensors": verified, "target_tensors": len(expected),
                   "embed_dim": 768, "depth": 12, "heads": 8,
                   "excluded_pretraining_head": [key for key in prefixed if key.startswith("backbone.lm_head.")],
                   "prefix_rule": "add backbone. unless already present; omit lm_head exactly as verify_pretrained_backbone; strict-load remaining feature backbone"}


def checkpoint_path(root, arm, stage):
    folder = "A0" if arm == "A0" else "A0prime_v2_own"
    name = "backbone_epoch30.pth" if stage == "backbone" else "vq_hbr_epoch100.pth"
    return Path(root) / "weights" / folder / name
