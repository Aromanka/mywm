"""
Convert JSONL trajectories (one full trajectory per line) into the TensorDict
episode format described in `mywm/DATA_FORMAT.md`.

Schema reference:
- `mywm/data/字段解释_v16.json`

User requirements implemented:
- **state / observation**: merge `metadata`, `cgm_data`, `sleep_data`, `steps_data`, `heart_rate_data`
  into a single numeric vector per CGM timestamp. The exact vectorization is left as TODO
  (placeholder functions), but the pipeline is runnable and shape-compatible.
- **action**: use `food_data` as the action source. We extract a fixed-length numeric vector per
  transition, currently based on summing `food_items[*].total_nutrition` (if present); the exact
  mapping can be customized later (placeholder hooks included).
- **exercise_data**: ignored.

Output:
- a single `.pt` file containing a TensorDict with keys: obs, action, reward (term optional)
  shaped (N, T, ...), where N is number of chunks across all JSONL lines and T=chunk_transitions+1.

Notes:
- Timeline is based on `cgm_data` samples (timestamp, value). We build transitions between
  consecutive CGM samples.
- Reward is currently a simple placeholder: delta-CGM (cgm[t+1] - cgm[t]). Replace if needed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from tensordict import TensorDict  # type: ignore

_HAS_TENSORDICT = True

from prepare_long_trajectories import chunk_long_trajectory_to_episodes


ISO_TS = "%Y-%m-%dT%H:%M:%S"

# Fixed dimensions for state/action vectors across all records
STATE_DIM = 1  # Currently: [cgm_value]. TODO: Expand when you implement full state vectorizer.
ACTION_DIM = 13  # Length of total_nutrition array (observed in data). Adjust if needed.


def _parse_iso(ts: str) -> datetime:
    # CGM/heart_rate timestamps look like "2025-07-10T00:00:00"
    return datetime.strptime(ts, ISO_TS)


def _parse_date(date_str: str) -> datetime.date:
    return datetime.strptime(date_str, "%Y-%m-%d").date()


def _safe_float(x: Any) -> float:
    if x is None:
        return float("nan")
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        s = x.strip()
        if s.lower() in {"nan", "none", ""}:
            return float("nan")
        try:
            return float(s)
        except ValueError:
            return float("nan")
    return float("nan")


def _is_finite(x: float) -> bool:
    return not (math.isnan(x) or math.isinf(x))


@dataclass(frozen=True)
class MealEvent:
    ts: datetime
    vec: torch.Tensor  # (act_dim,)


def state_vector_placeholder(
    *,
    metadata: Dict[str, Any],
    sleep_data: Dict[str, Any],
    steps_data: Dict[str, Any],
    heart_rate_data: Dict[str, Any],
    cgm_ts: datetime,
    cgm_value: float,
) -> torch.Tensor:
    """
    TODO: Replace with your own feature engineering.

    Minimal runnable baseline:
    - [cgm_value]
    
    IMPORTANT: Must return exactly STATE_DIM dimensions for all records.
    """
    vec = torch.zeros(STATE_DIM, dtype=torch.float32)
    vec[0] = _safe_float(cgm_value)
    return vec


def action_vector_placeholder_from_food_items(food_items: List[Dict[str, Any]]) -> torch.Tensor:
    """
    TODO: Replace with your own action encoding.

    Current behavior:
    - Sum `food_items[*].total_nutrition` if present and list-like.
    - Always returns ACTION_DIM dimensions (zero-padded if no data).
    
    IMPORTANT: Must return exactly ACTION_DIM dimensions for all records.
    """
    out = torch.zeros(ACTION_DIM, dtype=torch.float32)
    for it in food_items or []:
        tn = it.get("total_nutrition", None)
        if isinstance(tn, list) and len(tn) > 0:
            vals = [_safe_float(v) for v in tn]
            # Add to out, truncating if tn is longer than ACTION_DIM
            n = min(len(vals), ACTION_DIM)
            for i in range(n):
                out[i] += vals[i]
    return out


def extract_food_events(food_data: Dict[str, Any]) -> List[MealEvent]:
    """
    food_data example (observed in jsonl):
      {
        "2025-07-11": {
          "L": {"time": "12:36:00", "food_items": [ ... ]},
          "D": {"time": "19:01:00", "food_items": [ ... ]},
        },
        ...
      }
    """
    events: List[MealEvent] = []
    if not isinstance(food_data, dict):
        return events

    for day_str, meals in food_data.items():
        if not isinstance(meals, dict):
            continue
        day = _parse_date(day_str)
        for meal_name, meal in meals.items():
            if not isinstance(meal, dict):
                continue
            t_str = meal.get("time", None)
            if not isinstance(t_str, str):
                continue
            # expected "hh:mm:ss"
            try:
                dt = datetime.strptime(f"{day_str}T{t_str}", ISO_TS)
            except ValueError:
                continue
            food_items = meal.get("food_items", []) or []
            if not isinstance(food_items, list) or len(food_items) == 0:
                continue
            vec = action_vector_placeholder_from_food_items(food_items)
            events.append(MealEvent(ts=dt, vec=vec))

    events.sort(key=lambda e: e.ts)
    return events


def _infer_act_dim(events: List[MealEvent]) -> int:
    """Infer action dimension from food events. Should always be ACTION_DIM now."""
    if not events:
        return ACTION_DIM
    return ACTION_DIM  # All events now have fixed dimension


def build_long_trajectory_from_record(record: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build (obs_long, action_long, reward_long) from one JSONL line.

    Timeline:
    - Based on cgm_data sorted by timestamp.
    - obs_long length M, transitions L=M-1.
    """
    metadata = record.get("metadata", {}) or {}
    cgm_data = record.get("cgm_data", []) or []
    sleep_data = record.get("sleep_data", {}) or {}
    steps_data = record.get("steps_data", {}) or {}
    heart_rate_data = record.get("heart_rate_data", {}) or {}
    food_data = record.get("food_data", {}) or {}

    # Parse CGM points
    pts: List[Tuple[datetime, float]] = []
    for item in cgm_data:
        if not (isinstance(item, list) or isinstance(item, tuple)) or len(item) < 2:
            continue
        ts, val = item[0], item[1]
        if not isinstance(ts, str):
            continue
        try:
            dt = _parse_iso(ts)
        except ValueError:
            continue
        pts.append((dt, _safe_float(val)))
    pts.sort(key=lambda x: x[0])
    if len(pts) < 2:
        raise ValueError("Need at least 2 CGM points to form transitions.")

    # Food events -> actions aligned to CGM intervals
    events = extract_food_events(food_data)
    act_dim = _infer_act_dim(events)

    # Build obs vectors per CGM timestamp
    obs_vecs: List[torch.Tensor] = []
    for (dt, val) in pts:
        obs_vecs.append(
            state_vector_placeholder(
                metadata=metadata,
                sleep_data=sleep_data,
                steps_data=steps_data,
                heart_rate_data=heart_rate_data,
                cgm_ts=dt,
                cgm_value=val,
            )
        )
    obs_dim = int(obs_vecs[0].numel())
    for v in obs_vecs:
        if int(v.numel()) != obs_dim:
            raise ValueError("state vector dim must be constant across timesteps.")

    obs_long = torch.stack([v.to(dtype=torch.float32) for v in obs_vecs], dim=0)  # (M, obs_dim)
    M = obs_long.shape[0]
    L = M - 1

    # Initialize action_long as zeros; later we add meal vectors to the interval that contains the meal time.
    action_long = torch.zeros((L, act_dim), dtype=torch.float32)

    # Align meals:
    # For each event at time t_event, find i such that pts[i].ts <= t_event < pts[i+1].ts
    # and add its vector to action_long[i].
    if events:
        cgm_times = [t for (t, _) in pts]
        j = 0
        for ev in events:
            # advance j until next interval might contain event
            while j + 1 < len(cgm_times) and cgm_times[j + 1] <= ev.ts:
                j += 1
            if j >= L:
                continue
            if not (cgm_times[j] <= ev.ts < cgm_times[j + 1]):
                # if event is before first cgm timestamp, skip
                continue
            v = ev.vec
            if v.numel() < act_dim:
                tmp = torch.zeros((act_dim,), dtype=torch.float32)
                tmp[: v.numel()] = v
                v = tmp
            action_long[j] += v.to(dtype=torch.float32)

    # Reward placeholder: delta CGM value (next - current)
    cgm_vals = torch.tensor([_safe_float(v) for (_, v) in pts], dtype=torch.float32)  # (M,)
    reward_long = cgm_vals[1:] - cgm_vals[:-1]  # (L,)

    return obs_long, action_long, reward_long


def _is_td(obj: Any) -> bool:
    return _HAS_TENSORDICT and isinstance(obj, TensorDict)  # type: ignore[arg-type]


def _keys(obj: Any) -> List[str]:
    return list(obj.keys())


def _get(obj: Any, k: str) -> torch.Tensor:
    return obj[k]


def _concat_episode_batches(batches: List[Any]) -> Any:
    """
    Concatenate a list of episode batches along dim=0 (episode dimension).
    Works for:
    - TensorDict (preferred, requires tensordict)
    - dict-of-tensors fallback (when tensordict isn't installed)
    """
    if not batches:
        raise ValueError("No episodes produced. Check your input data and chunk settings.")

    keys0 = _keys(batches[0])
    for b in batches:
        if _keys(b) != keys0:
            raise ValueError("All episode batches must have identical keys.")

    out: Dict[str, torch.Tensor] = {}
    for k in keys0:
        if k == "_batch_size":
            continue
        out[k] = torch.cat([_get(b, k) for b in batches], dim=0)

    N_total = out[keys0[0]].shape[0]
    T = out[keys0[0]].shape[1]
    if _HAS_TENSORDICT:
        return TensorDict(out, batch_size=[N_total, T])  # type: ignore[misc]
    out["_batch_size"] = torch.tensor([N_total, T], dtype=torch.int64)
    return out


def main(argv: Optional[Tuple[str, ...]] = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input-jsonl", required=True)
    p.add_argument("--output-pt", required=True)
    p.add_argument("--chunk-transitions", type=int, required=True, help="K transitions per chunk episode.")
    p.add_argument("--stride", type=int, default=None, help="Stride between chunks (default=K).")
    p.add_argument("--max-lines", type=int, default=None, help="Optional limit for debugging.")
    args = p.parse_args(list(argv) if argv is not None else None)

    episodes: List[TensorDict] = []
    bad = 0
    total = 0

    with open(args.input_jsonl, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if args.max_lines is not None and line_idx >= args.max_lines:
                break
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                rec = json.loads(line)
                obs_long, action_long, reward_long = build_long_trajectory_from_record(rec)
                td_eps = chunk_long_trajectory_to_episodes(
                    obs_long=obs_long,
                    action_long=action_long,
                    reward_long=reward_long,
                    term_long=None,
                    chunk_transitions=args.chunk_transitions,
                    stride=args.stride,
                    device=torch.device("cpu"),
                )
                episodes.append(td_eps)
            except Exception as e:
                bad += 1
                print(f"[WARN] skip line {line_idx}: {e}")

    if bad:
        print(f"Skipped {bad}/{total} lines due to parse/validation errors.")
    dataset = _concat_episode_batches(episodes)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_pt)), exist_ok=True)
    torch.save(dataset, args.output_pt)
    print(f"Saved dataset: {args.output_pt}")
    print(f"Keys: {list(dataset.keys())}")
    print(
        f"obs: {tuple(dataset['obs'].shape)} action: {tuple(dataset['action'].shape)} reward: {tuple(dataset['reward'].shape)}"
    )
    if not _HAS_TENSORDICT:
        print("NOTE: tensordict is not installed; saved a dict-of-tensors fallback. Training requires TensorDict.")


if __name__ == "__main__":
    main()


