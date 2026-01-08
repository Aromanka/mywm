"""
Prepare continuous long-trajectory data into the episode-shaped TensorDict format
expected by this repo's world-model pretraining pipeline:

- `PWM.pretrain_wm()` loads a `.pt` file via `torch.load(path)`
- `Buffer.add_batch(td)` expects a TensorDict with shape (N, T, ...)
- `Buffer.sample()` returns (horizon+1, B, obs_dim) obs and (horizon, B, ...) act/rew

This script converts a single long trajectory into many fixed-length "episodes"
(chunks) with a 1-step shift so that Buffer's internal [1:] slicing of action/reward
produces correctly aligned (o_t, a_t, r_t) training tuples.

Typical usage:
1) Save your long trajectory as a dict or TensorDict:
   torch.save({"obs": obs, "action": act, "reward": rew}, "long_traj.pt")
   where:
     obs: (L+1, obs_dim)
     action: (L, act_dim)
     reward: (L,) or (L,1)
     term (optional): (L,) bool

2) Run:
   python -m mywm.prepare_long_trajectories --input long_traj.pt --output dataset.pt \
       --chunk-transitions 256 --stride 128

3) Use in training:
   python train_dflex.py ... general.pretrain=dataset.pt general.pretrain_steps=XX
"""

from __future__ import annotations

import argparse
from typing import Optional, Dict, Any, Tuple, Union

import torch
try:
    from tensordict import TensorDict  # type: ignore

    _HAS_TENSORDICT = True
except Exception:  # pragma: no cover
    TensorDict = None  # type: ignore
    _HAS_TENSORDICT = False


def _as_2d_reward(reward: torch.Tensor) -> torch.Tensor:
    """Ensure reward is shape (L,) (not (L,1) or other)."""
    if reward.ndim == 2 and reward.shape[-1] == 1:
        return reward.squeeze(-1)
    if reward.ndim == 1:
        return reward
    raise ValueError(f"reward must be (L,) or (L,1). Got {tuple(reward.shape)}")


def chunk_long_trajectory_to_episodes(
    *,
    obs_long: torch.Tensor,  # (L+1, obs_dim)
    action_long: torch.Tensor,  # (L, act_dim)
    reward_long: torch.Tensor,  # (L,) or (L,1)
    term_long: Optional[torch.Tensor] = None,  # (L,) bool
    chunk_transitions: int,
    stride: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Union["TensorDict", Dict[str, torch.Tensor]]:
    """
    Convert a single continuous trajectory into a batch of fixed-length episode chunks.

    Output TensorDict keys and shapes:
    - obs:    (N, T, obs_dim) float32
    - action: (N, T, act_dim) float32, with action[:,0]=NaN placeholder
    - reward: (N, T) float32, with reward[:,0]=NaN placeholder
    - term:   (N, T) bool (optional), with term[:,0]=False placeholder

    Where:
    - L = number of transitions in the long trajectory
    - chunk_transitions = K (transitions per chunk)
    - T = K + 1 (time steps per chunk)
    - N = number of chunks
    """
    if stride is None:
        stride = chunk_transitions
    if chunk_transitions <= 0:
        raise ValueError("chunk_transitions must be > 0")
    if stride <= 0:
        raise ValueError("stride must be > 0")

    obs_long = torch.as_tensor(obs_long)
    action_long = torch.as_tensor(action_long)
    reward_long = _as_2d_reward(torch.as_tensor(reward_long))
    if term_long is not None:
        term_long = torch.as_tensor(term_long)

    if obs_long.ndim != 2:
        raise ValueError(f"obs must be 2D (L+1, obs_dim). Got {tuple(obs_long.shape)}")
    if action_long.ndim != 2:
        raise ValueError(
            f"action must be 2D (L, act_dim). Got {tuple(action_long.shape)}"
        )
    if reward_long.ndim != 1:
        raise ValueError(f"reward must be 1D after squeeze. Got {tuple(reward_long.shape)}")
    if term_long is not None and term_long.ndim != 1:
        raise ValueError(f"term must be 1D (L,). Got {tuple(term_long.shape)}")

    L_plus_1, obs_dim = obs_long.shape
    L, act_dim = action_long.shape
    if L_plus_1 != L + 1:
        raise ValueError(
            f"Expected obs length L+1 to match action length L: obs={L_plus_1}, action={L}"
        )
    if reward_long.shape[0] != L:
        raise ValueError(
            f"Expected reward length L to match action length L: reward={reward_long.shape[0]}, action={L}"
        )
    if term_long is not None and term_long.shape[0] != L:
        raise ValueError(
            f"Expected term length L to match action length L: term={term_long.shape[0]}, action={L}"
        )

    K = chunk_transitions
    if L < K:
        raise ValueError(
            f"Long trajectory has only L={L} transitions, but chunk_transitions={K}."
        )

    # Number of chunks such that s+K <= L
    # s are transition indices; obs slicing needs up to s+K inclusive => s+K+1 in obs space
    num_chunks = 1 + (L - K) // stride
    T = K + 1

    if device is None:
        device = obs_long.device

    obs = torch.zeros((num_chunks, T, obs_dim), dtype=torch.float32, device=device)
    action = torch.full(
        (num_chunks, T, act_dim), float("nan"), dtype=torch.float32, device=device
    )
    reward = torch.full((num_chunks, T), float("nan"), dtype=torch.float32, device=device)
    term = None
    if term_long is not None:
        term = torch.zeros((num_chunks, T), dtype=torch.bool, device=device)

    # Fill chunks
    for i in range(num_chunks):
        s = i * stride
        # obs: (K+1, obs_dim)
        obs_chunk = obs_long[s : s + K + 1]
        act_chunk = action_long[s : s + K]  # (K, act_dim) corresponds to transitions
        rew_chunk = reward_long[s : s + K]  # (K,)

        if obs_chunk.shape[0] != K + 1:
            # should not happen given num_chunks formula, but keep it safe
            break

        obs[i] = obs_chunk.to(device=device, dtype=torch.float32)
        action[i, 1:] = act_chunk.to(device=device, dtype=torch.float32)
        reward[i, 1:] = rew_chunk.to(device=device, dtype=torch.float32)

        if term is not None:
            term_chunk = term_long[s : s + K].to(device=device)
            term[i, 1:] = term_chunk.bool()

    data: Dict[str, Any] = {"obs": obs, "action": action, "reward": reward}
    if term is not None:
        data["term"] = term
    if _HAS_TENSORDICT:
        return TensorDict(data, batch_size=[num_chunks, T])  # type: ignore[misc]
    # Fallback: return a plain dict; caller can torch.save it, but training requires TensorDict.
    data["_batch_size"] = torch.tensor([num_chunks, T], dtype=torch.int64)
    return data


def _load_long_traj(input_path: str, obs_key: str, action_key: str, reward_key: str, term_key: str):
    obj = torch.load(input_path, map_location="cpu")
    if _HAS_TENSORDICT and isinstance(obj, TensorDict):  # type: ignore[arg-type]
        src = obj
    elif isinstance(obj, dict):
        src = obj
    else:
        raise TypeError(
            f"Unsupported input type {type(obj)}. Expected dict or TensorDict."
        )

    obs = src[obs_key]
    action = src[action_key]
    reward = src[reward_key]
    term = (
        src.get(term_key, None)
        if isinstance(src, dict)
        else (src[term_key] if term_key in src.keys() else None)
    )
    return obs, action, reward, term


def main(argv: Optional[Tuple[str, ...]] = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Path to a .pt containing a long trajectory.")
    p.add_argument("--output", required=True, help="Output .pt path for episode-shaped TensorDict.")
    p.add_argument("--chunk-transitions", type=int, required=True, help="K transitions per chunk episode.")
    p.add_argument("--stride", type=int, default=None, help="Stride between chunks (default=K).")
    p.add_argument("--obs-key", type=str, default="obs")
    p.add_argument("--action-key", type=str, default="action")
    p.add_argument("--reward-key", type=str, default="reward")
    p.add_argument("--term-key", type=str, default="term")
    args = p.parse_args(list(argv) if argv is not None else None)

    obs, action, reward, term = _load_long_traj(
        args.input, args.obs_key, args.action_key, args.reward_key, args.term_key
    )
    td = chunk_long_trajectory_to_episodes(
        obs_long=obs,
        action_long=action,
        reward_long=reward,
        term_long=term,
        chunk_transitions=args.chunk_transitions,
        stride=args.stride,
        device=torch.device("cpu"),
    )
    torch.save(td, args.output)
    print(f"Saved episode dataset to: {args.output}")
    if isinstance(td, dict):
        print("NOTE: tensordict is not installed; saved a dict-of-tensors fallback. Training requires TensorDict.")
        print(f"Keys: {list(td.keys())}")
        print(
            f"obs: {tuple(td['obs'].shape)}, action: {tuple(td['action'].shape)}, reward: {tuple(td['reward'].shape)}"
        )
    else:
        print(f"Keys: {list(td.keys())}")
        print(
            f"obs: {tuple(td['obs'].shape)}, action: {tuple(td['action'].shape)}, reward: {tuple(td['reward'].shape)}"
        )


if __name__ == "__main__":
    main()


