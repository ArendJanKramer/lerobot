"""Convert a Physical AI Studio Pi05 checkpoint to LeRobot pretrained_model format.

Physical AI Studio uses MEAN_STD normalization: (x - mean) / std
LeRobot Pi05 uses QUANTILES normalization: 2*(x - q01)/(q99 - q01) - 1

These are mathematically different, so we can't just swap q01/q99 for mean/std.
Instead, we change LeRobot's config to use MEAN_STD normalization and provide
the mean/std tensors from the Physical AI Studio checkpoint.

Usage:
    python convert_physicalai_to_lerobot.py \
        --physicalai-ckpt tmp_models/loss=0.1817.ckpt \
        --lerobot-model tmp_models/040000/pretrained_model \
        --output tmp_models/converted_physicalai
"""

import argparse
import json
import logging
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert Physical AI Studio Pi05 to LeRobot format")
    parser.add_argument(
        "--physicalai-ckpt",
        type=Path,
        required=True,
        help="Path to Physical AI Studio .ckpt file (e.g., loss=0.1817.ckpt)",
    )
    parser.add_argument(
        "--lerobot-model",
        type=Path,
        required=True,
        help="Path to a LeRobot pretrained_model directory (used as template for config/structure)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for the converted LeRobot model",
    )
    return parser.parse_args()


def extract_model_weights(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Extract model weights (excluding preprocessor/postprocessor buffers)."""
    model_weights = {}
    for key, value in state_dict.items():
        if key.startswith("_preprocessor.") or key.startswith("_postprocessor."):
            continue
        model_weights[key] = value
    return model_weights


def extract_norm_stats(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Extract normalization mean/std from Physical AI Studio checkpoint."""
    stats = {}

    prefix_map = {
        "_preprocessor._state_action_normalizer.buffer_state.mean": "observation.state.mean",
        "_preprocessor._state_action_normalizer.buffer_state.std": "observation.state.std",
        "_preprocessor._state_action_normalizer.buffer_action.mean": "action.mean",
        "_preprocessor._state_action_normalizer.buffer_action.std": "action.std",
    }

    for ckpt_key, lerobot_key in prefix_map.items():
        if ckpt_key in state_dict:
            stats[lerobot_key] = state_dict[ckpt_key].float().cpu()
        else:
            logger.warning("Missing key in checkpoint: %s", ckpt_key)

    return stats


def build_preprocessor_config(
    original_config: dict,
    norm_mode: str = "MEAN_STD",
) -> dict:
    """Build preprocessor config, changing QUANTILES -> MEAN_STD in the norm_map."""
    config = json.loads(json.dumps(original_config))  # deep copy

    for step in config.get("steps", []):
        if "normalizer" in step.get("registry_name", ""):
            step["config"]["norm_map"] = {
                "VISUAL": "IDENTITY",
                "STATE": norm_mode,
                "ACTION": norm_mode,
            }

    return config


def build_postprocessor_config(
    original_config: dict,
    norm_mode: str = "MEAN_STD",
) -> dict:
    """Build postprocessor config, changing QUANTILES -> MEAN_STD in the norm_map."""
    config = json.loads(json.dumps(original_config))  # deep copy

    for step in config.get("steps", []):
        if "unnormalizer" in step.get("registry_name", ""):
            step["config"]["norm_map"] = {
                "VISUAL": "IDENTITY",
                "STATE": norm_mode,
                "ACTION": norm_mode,
            }

    return config


def update_model_config(
    original_config: dict,
    physicalai_hparams: dict,
) -> dict:
    """Update config.json to reflect Physical AI Studio training parameters."""
    config = json.loads(json.dumps(original_config))  # deep copy

    # Update parameters that differ between the two training runs
    config["n_action_steps"] = physicalai_hparams.get("n_action_steps", config["n_action_steps"])
    config["max_state_dim"] = physicalai_hparams.get("max_state_dim", config["max_state_dim"])

    # Update normalization_mapping to MEAN_STD
    config["normalization_mapping"] = {
        "VISUAL": "IDENTITY",
        "STATE": "MEAN_STD",
        "ACTION": "MEAN_STD",
    }

    return config


def main() -> None:
    args = parse_args()

    # Validate inputs
    if not args.physicalai_ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.physicalai_ckpt}")
    if not args.lerobot_model.exists():
        raise FileNotFoundError(f"LeRobot model directory not found: {args.lerobot_model}")

    args.output.mkdir(parents=True, exist_ok=True)

    # --- Load Physical AI Studio checkpoint ---
    logger.info("Loading Physical AI Studio checkpoint: %s", args.physicalai_ckpt)
    ckpt = torch.load(str(args.physicalai_ckpt), map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"]
    hparams = ckpt.get("hyper_parameters", {})

    # --- Extract model weights ---
    logger.info("Extracting model weights...")
    model_weights = extract_model_weights(state_dict)
    logger.info("  Found %d model weight tensors", len(model_weights))

    # Save model weights as safetensors
    save_file(model_weights, str(args.output / "model.safetensors"))
    logger.info("  Saved model.safetensors")

    # --- Extract and save normalization stats ---
    logger.info("Extracting normalization statistics...")
    preprocessor_stats = extract_norm_stats(state_dict)
    for key, tensor in preprocessor_stats.items():
        logger.info("  %s: shape=%s, values=%s", key, tensor.shape, tensor.tolist()[:3])

    # Save preprocessor stats (mean/std for observation.state and action)
    pre_state_file = "policy_preprocessor_step_2_normalizer_processor.safetensors"
    save_file(preprocessor_stats, str(args.output / pre_state_file))
    logger.info("  Saved %s", pre_state_file)

    # For postprocessor, we only need action stats
    postprocessor_stats = {
        k: v for k, v in preprocessor_stats.items() if k.startswith("action.")
    }
    post_state_file = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    save_file(postprocessor_stats, str(args.output / post_state_file))
    logger.info("  Saved %s", post_state_file)

    # --- Update and save configs ---
    logger.info("Updating configuration files...")

    # config.json
    with open(args.lerobot_model / "config.json") as f:
        original_model_config = json.load(f)
    new_model_config = update_model_config(original_model_config, hparams)
    with open(args.output / "config.json", "w") as f:
        json.dump(new_model_config, f, indent=4)
    logger.info("  Saved config.json (n_action_steps=%d, max_state_dim=%d, norm=MEAN_STD)",
                new_model_config["n_action_steps"], new_model_config["max_state_dim"])

    # policy_preprocessor.json
    with open(args.lerobot_model / "policy_preprocessor.json") as f:
        original_pre_config = json.load(f)
    new_pre_config = build_preprocessor_config(original_pre_config)
    with open(args.output / "policy_preprocessor.json", "w") as f:
        json.dump(new_pre_config, f, indent=2)
    logger.info("  Saved policy_preprocessor.json (norm_map -> MEAN_STD)")

    # policy_postprocessor.json
    with open(args.lerobot_model / "policy_postprocessor.json") as f:
        original_post_config = json.load(f)
    new_post_config = build_postprocessor_config(original_post_config)
    with open(args.output / "policy_postprocessor.json", "w") as f:
        json.dump(new_post_config, f, indent=2)
    logger.info("  Saved policy_postprocessor.json (norm_map -> MEAN_STD)")

    # Copy train_config.json if it exists
    train_config_path = args.lerobot_model / "train_config.json"
    if train_config_path.exists():
        shutil.copy2(train_config_path, args.output / "train_config.json")

    # --- Summary ---
    logger.info("")
    logger.info("=" * 60)
    logger.info("Conversion complete! Output: %s", args.output)
    logger.info("=" * 60)
    logger.info("")
    logger.info("Key changes from the original LeRobot model:")
    logger.info("  1. Normalization: QUANTILES -> MEAN_STD")
    logger.info("     - LeRobot uses: 2*(x - q01)/(q99 - q01) - 1")
    logger.info("     - PhysAI uses:  (x - mean) / std")
    logger.info("  2. n_action_steps: %d -> %d",
                original_model_config["n_action_steps"], new_model_config["n_action_steps"])
    logger.info("  3. max_state_dim: %d -> %d",
                original_model_config["max_state_dim"], new_model_config["max_state_dim"])
    logger.info("")
    logger.info("To use with lerobot-record:")
    logger.info("  lerobot-record --policy.path=%s ...", args.output)


if __name__ == "__main__":
    main()
