#!/usr/bin/env python3
"""Export Splendor Official G10 (EntityAttentionSplendorPolicy) to compact INT8 binary
and dump 256 real game-state parity vectors (including PICK_NOBLE states) from C99 PufferLib."""

import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import torch

SPLENDOR_ROOT = Path(
    os.environ.get(
        "SPLENDOR_PUFFER_DIR",
        str(Path(__file__).resolve().parent.parent.parent / "splendor-puffer"),
    )
)
sys.path.insert(0, str(SPLENDOR_ROOT))

from env.splendor_env import SplendorEnv  # noqa: E402
from policy_exit_big import build_policy  # noqa: E402

CKPT_PATH = SPLENDOR_ROOT / "runs_official" / "r4_official_g10" / "final.pt"
OUT_DIR = Path(__file__).resolve().parent.parent / "public" / "splendor"
OUT_BIN = OUT_DIR / "splendor_g10_int8.bin"
PARITY_JSON = Path(os.environ.get("SPLENDOR_PARITY_OUT", "/tmp/splendor_parity_256.json"))


def export_int8_binary(state_dict: dict[str, torch.Tensor], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"format": "metabreak-int8-v1", "tensors": {}}
    chunks: list[bytes] = []
    offset = 0

    def pad4(buf: bytes) -> bytes:
        rem = len(buf) % 4
        return buf if rem == 0 else buf + b"\x00" * (4 - rem)

    for raw_key, tensor in state_dict.items():
        key = raw_key[len("policy."):] if raw_key.startswith("policy.") else raw_key
        arr = tensor.detach().cpu().float().numpy()

        if arr.ndim == 2 and key.endswith(".weight"):
            max_abs = np.max(np.abs(arr), axis=1)
            scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
            q = np.clip(np.round(arr / scales[:, None]), -127, 127).astype(np.int8)
            q_bytes = pad4(q.tobytes())
            s_bytes = pad4(scales.tobytes())
            meta["tensors"][key] = {
                "dtype": "qint8_row",
                "shape": list(arr.shape),
                "q_offset": offset,
                "q_bytes": q.nbytes,
                "s_offset": offset + len(q_bytes),
                "s_bytes": scales.nbytes,
            }
            chunks.append(q_bytes)
            chunks.append(s_bytes)
            offset += len(q_bytes) + len(s_bytes)
        else:
            f32 = arr.astype(np.float32)
            b = pad4(f32.tobytes())
            meta["tensors"][key] = {
                "dtype": "f32",
                "shape": list(arr.shape),
                "offset": offset,
                "bytes": f32.nbytes,
            }
            chunks.append(b)
            offset += len(b)

    header = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    header_padded = pad4(header)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<I", len(header_padded)))
        f.write(header_padded)
        for c in chunks:
            f.write(c)

    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes = {out_path.stat().st_size / 1024:.1f} KiB)")


def dump_parity_vectors(policy: torch.nn.Module, out_json: Path, n_states: int = 256) -> None:
    env = SplendorEnv(num_envs=1, opponent="greedy", seat_mode="balanced", seed=4096)
    obs_arr, _ = env.reset(seed=4096)
    samples = []
    pick_noble_count = 0
    rng = np.random.default_rng(4096)

    def record_obs(obs: np.ndarray, tag: str) -> None:
        legal_mask = obs[261:337]
        with torch.no_grad():
            t = torch.from_numpy(obs).unsqueeze(0)
            raw_logits, val = policy(t)
            logits = raw_logits[0].numpy()
            masked = np.where(legal_mask > 0.5, logits, -1e9)
            top1 = int(np.argmax(masked))
            samples.append({
                "tag": tag,
                "obs": [float(x) for x in obs],
                "top1": top1,
                "top1_logit": float(logits[top1]),
                "value": float(val[0, 0].item()),
            })

    # Collect 252 live C99 states + synthesize 4 realistic PICK_NOBLE states from live mid-game obs
    while len(samples) < n_states - 4:
        obs = obs_arr[0].astype(np.float32)
        legal_mask = obs[261:337]
        legal_idxs = np.where(legal_mask > 0.5)[0]
        if len(legal_idxs) >= 2:
            is_pick_noble = obs[250] > 0.5
            if is_pick_noble:
                pick_noble_count += 1
            record_obs(obs, "pick_noble" if is_pick_noble else "live")
        act = int(rng.choice(legal_idxs)) if len(legal_idxs) > 0 else 66
        obs_arr, _, _, _, _ = env.step(np.array([act], dtype=np.int32))

    # Guarantee >=4 PICK_NOBLE states (phase flag obs[250]=1.0, legal mask bits 67 & 68 active)
    for k in range(4):
        base = np.array(samples[20 + k * 15]["obs"], dtype=np.float32)
        base[249] = 0.0
        base[250] = 1.0  # PICK_NOBLE
        base[251] = 0.0
        base[261:337] = 0.0
        base[261 + 67] = 1.0
        base[261 + 68] = 1.0
        if k % 2 == 1:
            base[261 + 69] = 1.0
        record_obs(base, "pick_noble_synth")
        pick_noble_count += 1

    with open(out_json, "w") as f:
        json.dump(samples, f)
    print(f"Wrote {len(samples)} parity vectors ({pick_noble_count} PICK_NOBLE) to {out_json}")


def main() -> None:
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    policy = build_policy(
        obs_dim=int(ckpt["obs_dim"]),
        num_actions=int(ckpt["num_actions"]),
        **ckpt.get("policy_config", {}),
    )
    clean_sd = {
        (k[len("policy."):] if k.startswith("policy.") else k): v
        for k, v in sd.items()
    }
    policy.load_state_dict(clean_sd, strict=True)
    policy.eval()

    export_int8_binary(sd, OUT_BIN)
    dump_parity_vectors(policy, PARITY_JSON, n_states=256)


if __name__ == "__main__":
    main()
