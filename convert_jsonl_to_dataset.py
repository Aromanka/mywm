"""
Convert JSONL trajectories (one full trajectory per line) into the TensorDict
episode format described in `mywm/DATA_FORMAT.md`.

Schema reference:
- `mywm/data/字段解释_v16.json`

User requirements implemented:
- **state / observation** (STATE_DIM=dynamic): Each observation contains FUTURE CGM values within 
  a time window (default 3 hours = 180 minutes). 
  - obs[i] = [cgm_i, cgm_{i+1}, ..., cgm_{i+k}, -1, -1, ...] where all cgm points fall within 
    the time window [timestamp_i, timestamp_i + future_window_minutes].
  - Padded with -1 if fewer CGM points available (e.g., at trajectory end).
  - STATE_DIM is inferred from median CGM sampling interval and future_window_minutes.
  - TODO: Optionally append other features (metadata, sleep, steps, heart_rate) after CGM sequence.
  
- **action** (ACTION_DIM=13): Each MEAL ("B"=breakfast, "L"=lunch, "D"=dinner) is ONE action.
  Encoded as total_nutrition vector: [name, amount, mass, calories, fat, carbs, protein,
                                       RDS, SDS, RS, fiber, amylose, amylopectin]
  If a meal has multiple food_items, their total_nutrition arrays are summed.
  Meals are aligned to CGM intervals: meal at time t_meal goes into interval [cgm_i, cgm_{i+1})
  where cgm_i <= t_meal < cgm_{i+1}.
  
- **reward**: Aligned with actions (one reward per transition/interval).
  Reward = blood glucose quality score of cgm_{t+1} (result after executing action at time t).
  Score ∈ [0, 1]: optimal at glucose=5.0 mmol/L, linearly decreasing for values farther from 5.0,
  and 0 for glucose < 3.9 or > 7.8 (clinical unhealthy range).
  
- **exercise_data**: Ignored in current version.

Output:
- a single `.pt` file containing a TensorDict with keys: obs, action, reward (term optional)
  shaped (N, T, ...), where:
  - N = number of chunks across all JSONL lines
  - T = chunk_transitions + 1 (e.g., 257 for chunk_transitions=256)
  - obs: (N, T, STATE_DIM)
  - action: (N, T, ACTION_DIM)
  - reward: (N, T)

Timeline structure:
- Based on `cgm_data` samples (timestamp, value), which form M consecutive observations.
- Transitions L = M - 1, each spanning interval [cgm_i, cgm_{i+1}).
- Meals are event-driven: assigned to the CGM interval containing their timestamp.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from tensordict import TensorDict  # type: ignore

_HAS_TENSORDICT = True

from prepare_long_trajectories import chunk_long_trajectory_to_episodes


ISO_TS = "%Y-%m-%dT%H:%M:%S"

# ========== Fixed Dimensions for State/Action Vectors ==========
# These must be constant across all JSONL records to enable batching.

# STATE_DIM: Dimension of observation vector at each timestep
# Will be computed dynamically based on future_window_minutes and CGM sampling rate.
# Observation = [cgm_current, cgm_current+1, ..., cgm_current+k] where all points within future window.
# Padded with -1 if fewer points available.
STATE_DIM = None  # Set during runtime based on data

# ACTION_DIM: Dimension of meal action vector
# Corresponds to total_nutrition array: [name, amount, mass, calories, fat, carbs, protein,
#                                         RDS, SDS, RS, fiber, amylose, amylopectin]
# Each meal ("B"=breakfast, "L"=lunch, "D"=dinner) is encoded as a 13-dim nutrition vector.
ACTION_DIM = 13

# ========== Padding Values ==========
# Values used to replace NaN/Inf and for padding missing data
OBS_PAD_VALUE = -1.0  # Padding value for observations (missing CGM values)
ACTION_PAD_VALUE = 0.0  # Padding value for actions (missing/invalid nutrition values)
REWARD_PAD_VALUE = 0.0  # Padding value for rewards (missing/invalid reward values)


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


def evaluate_single_glucose(glucose: float) -> float:
    """
    Evaluate the quality of a single blood glucose value.
    
    Scoring rule (based on clinical guidelines):
    - glucose < 3.9 or > 7.8: score = 0.0 (out of healthy range)
    - glucose == 5.0: score = 1.0 (optimal)
    - glucose in [3.9, 5.0): linearly interpolate from 0 to 1
    - glucose in (5.0, 7.8]: linearly interpolate from 1 to 0
    
    Args:
        glucose: Blood glucose value in mmol/L
    
    Returns:
        Score in [0, 1], where 1.0 is optimal
    
    Reference:
        Normal fasting glucose: 3.9-5.6 mmol/L
        Post-meal glucose: should stay < 7.8 mmol/L
    """
    if not _is_finite(glucose):
        return 0.0
    
    if glucose < 3.9 or glucose > 7.8:
        return 0.0
    elif glucose < 5.0:
        # In range [3.9, 5.0): linearly scale from 0 to 1
        distance = 5.0 - glucose
        max_distance = 5.0 - 3.9
        return 1.0 - distance / max_distance
    else:
        # In range [5.0, 7.8]: linearly scale from 1 to 0
        distance = glucose - 5.0
        max_distance = 7.8 - 5.0
        return 1.0 - distance / max_distance


@dataclass(frozen=True)
class MealEvent:
    """
    Represents ONE meal action (e.g., breakfast "B", lunch "L", or dinner "D").
    
    Attributes:
        ts: Datetime when the meal was consumed (date + time, e.g., "2025-07-11T12:36:00")
        vec: Action vector (ACTION_DIM=13 dimensions) encoding the meal's total nutrition
    """
    ts: datetime
    vec: torch.Tensor  # (ACTION_DIM,)


def build_future_cgm_window(
    current_idx: int,
    cgm_points: List[Tuple[datetime, float]],
    future_window_minutes: int,
    state_dim: int,
) -> torch.Tensor:
    """
    Build observation vector: future CGM values within a time window.
    
    Args:
        current_idx: Index of current CGM point in cgm_points
        cgm_points: List of (timestamp, cgm_value) sorted by timestamp
        future_window_minutes: Time window length in minutes
        state_dim: Fixed dimension for the observation vector (max possible CGM points in window)
    
    Returns:
        Tensor of shape (state_dim,) containing:
        - cgm_points within [current_time, current_time + future_window_minutes]
        - Padded with -1 if fewer points available
    
    Example:
        If current CGM is at 12:00, future_window_minutes=180 (3 hours),
        observation = [cgm_12:00, cgm_12:05, cgm_12:10, ..., cgm_14:55, -1, -1, ...]
    """
    vec = torch.full((state_dim,), OBS_PAD_VALUE, dtype=torch.float32)
    
    current_time = cgm_points[current_idx][0]
    window_end_time = current_time + timedelta(minutes=future_window_minutes)
    
    filled_count = 0
    for i in range(current_idx, len(cgm_points)):
        ts, val = cgm_points[i]
        if ts < window_end_time:
            if filled_count < state_dim:
                float_val = _safe_float(val)
                # Replace NaN/Inf with padding value
                if not _is_finite(float_val):
                    float_val = OBS_PAD_VALUE
                vec[filled_count] = float_val
                filled_count += 1
        else:
            break
    
    return vec


def action_vector_from_meal(food_items: List[Dict[str, Any]]) -> torch.Tensor:
    """
    Extract action vector from ONE MEAL (e.g., "B", "L", or "D").
    
    A meal is represented by its total nutritional content (13-dim vector):
    - [name, amount, mass, calories, fat, carbs, protein, RDS, SDS, RS, fiber, amylose, amylopectin]
    
    Current behavior:
    - If a meal contains multiple food_items, sum their total_nutrition arrays.
    - Always returns ACTION_DIM (13) dimensions (zero-padded if no data).
    
    TODO: Replace with your own meal encoding if needed.
    
    IMPORTANT: Must return exactly ACTION_DIM dimensions for all records.
    """
    out = torch.zeros(ACTION_DIM, dtype=torch.float32)
    for it in food_items or []:
        tn = it.get("total_nutrition", None)
        if isinstance(tn, list) and len(tn) > 0:
            vals = [_safe_float(v) for v in tn]
            # Replace NaN/Inf with padding value (no nutrition contribution)
            vals = [v if _is_finite(v) else ACTION_PAD_VALUE for v in vals]
            # Add to out, truncating if tn is longer than ACTION_DIM
            n = min(len(vals), ACTION_DIM)
            for i in range(n):
                out[i] += vals[i]
    return out


def extract_food_events(food_data: Dict[str, Any]) -> List[MealEvent]:
    """
    Extract meal events from food_data.
    
    Each meal ("B"=breakfast, "L"=lunch, "D"=dinner) becomes ONE action event.
    
    food_data structure:
      {
        "2025-07-11": {
          "L": {"time": "12:36:00", "food_items": [...]},
          "D": {"time": "19:01:00", "food_items": [...]},
        },
        "2025-07-12": {
          "B": {"time": "08:20:00", "food_items": [...]},
          ...
        },
        ...
      }
    
    Returns:
        List of MealEvent, each with:
        - ts: datetime of the meal (date + time)
        - vec: action vector (ACTION_DIM=13 dimensions) representing total nutrition
    """
    events: List[MealEvent] = []
    if not isinstance(food_data, dict):
        return events

    for day_str, meals in food_data.items():
        if not isinstance(meals, dict):
            continue
        day = _parse_date(day_str)
        for meal_name, meal in meals.items():  # meal_name: "B", "L", "D", etc.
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
            # Convert this meal to an action vector
            vec = action_vector_from_meal(food_items)
            events.append(MealEvent(ts=dt, vec=vec))

    events.sort(key=lambda e: e.ts)
    return events


def _infer_act_dim(events: List[MealEvent]) -> int:
    """Infer action dimension from food events. Should always be ACTION_DIM now."""
    if not events:
        return ACTION_DIM
    return ACTION_DIM  # All events now have fixed dimension


def build_long_trajectory_from_record(
    record: Dict[str, Any],
    future_window_minutes: int = 180,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build (obs_long, action_long, reward_long) from one JSONL line.

    Timeline:
    - Based on cgm_data sorted by timestamp.
    - obs_long length M, transitions L=M-1.
    
    Args:
        record: One JSONL record (dict)
        future_window_minutes: Time window for future CGM observations (default 3 hours = 180 min)
    
    Returns:
        obs_long: (M, state_dim) where state_dim = max CGM points in future window
        action_long: (L, ACTION_DIM)
        reward_long: (L,)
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

    # Infer STATE_DIM: estimate maximum CGM points in future window
    # Based on median sampling interval
    if len(pts) >= 3:
        intervals = [(pts[i+1][0] - pts[i][0]).total_seconds() / 60.0 for i in range(len(pts)-1)]
        median_interval_minutes = sorted(intervals)[len(intervals) // 2]
        state_dim = max(1, int(future_window_minutes / median_interval_minutes) + 2)
    else:
        # Fallback: assume 5-minute sampling
        state_dim = max(1, int(future_window_minutes / 5.0) + 2)
    
    # Food events -> actions aligned to CGM intervals
    events = extract_food_events(food_data)
    act_dim = _infer_act_dim(events)

    # Build obs vectors per CGM timestamp
    obs_vecs: List[torch.Tensor] = []
    for i in range(len(pts)):
        obs_vecs.append(
            build_future_cgm_window(
                current_idx=i,
                cgm_points=pts,
                future_window_minutes=future_window_minutes,
                state_dim=state_dim,
            )
        )
    obs_dim = state_dim

    obs_long = torch.stack([v.to(dtype=torch.float32) for v in obs_vecs], dim=0)  # (M, obs_dim)
    M = obs_long.shape[0]
    L = M - 1

    # Initialize action_long as zeros; we'll assign meal vectors to their corresponding CGM intervals.
    action_long = torch.zeros((L, act_dim), dtype=torch.float32)

    # ========== Time Alignment: Meals → CGM Intervals ==========
    # Timeline structure:
    #   obs:    o_0 -------- o_1 -------- o_2 -------- ... -------- o_{M-1}
    #           [cgm_0]      [cgm_1]      [cgm_2]                   [cgm_{M-1}]
    #   action:      a_0          a_1          a_2        ...    a_{L-1}
    #   reward:      r_0          r_1          r_2        ...    r_{L-1}
    #
    # Each action a_i represents what happened during interval [cgm_i, cgm_{i+1}).
    # For each meal at time t_meal, we find interval i such that:
    #     cgm_times[i] <= t_meal < cgm_times[i+1]
    # and assign (or accumulate if multiple meals fall in same interval) the meal vector to action_long[i].
    #
    # Note: Typically B/L/D are hours apart, so they rarely collide in the same CGM interval
    # (CGM sampling is usually 5-15 min). If collision occurs, we sum the nutrition vectors.
    if events:
        cgm_times = [t for (t, _) in pts]
        j = 0  # current CGM interval index
        for ev in events:
            # Advance j to find the interval containing this meal
            while j + 1 < len(cgm_times) and cgm_times[j + 1] <= ev.ts:
                j += 1
            if j >= L:
                # Meal is after the last CGM point; skip
                continue
            if not (cgm_times[j] <= ev.ts < cgm_times[j + 1]):
                # Meal is before the first CGM timestamp; skip
                continue
            
            v = ev.vec
            if v.numel() < act_dim:
                # Should not happen if action_vector_from_meal always returns ACTION_DIM
                tmp = torch.zeros((act_dim,), dtype=torch.float32)
                tmp[: v.numel()] = v
                v = tmp
            # Assign meal vector to this CGM interval
            # Note: += handles rare case of multiple meals in same interval
            action_long[j] += v.to(dtype=torch.float32)

    # ========== Reward: Aligned with Actions ==========
    # Reward r_i corresponds to the outcome of action a_i (meal in interval [cgm_i, cgm_{i+1})).
    # Reward = quality score of resulting blood glucose level (cgm_{i+1}).
    #
    # Scoring rule:
    # - glucose == 5.0 mmol/L → reward = 1.0 (optimal)
    # - glucose in [3.9, 7.8] → reward linearly scaled based on distance from 5.0
    # - glucose < 3.9 or > 7.8 → reward = 0.0 (out of healthy range)
    #
    # This encourages the model to learn actions (meals) that keep glucose in healthy range.
    cgm_vals = [_safe_float(v) for (_, v) in pts]  # (M,)
    # Compute rewards safely, ensuring no NaN values
    reward_list = []
    for i in range(L):
        if i + 1 < len(cgm_vals):
            glucose_val = cgm_vals[i + 1]
            reward_val = evaluate_single_glucose(glucose_val)
            # Ensure reward is finite (should always be, but double-check)
            if not _is_finite(reward_val):
                reward_val = REWARD_PAD_VALUE
            reward_list.append(reward_val)
        else:
            # Fallback: if index out of bounds, use padding value
            reward_list.append(REWARD_PAD_VALUE)
    reward_long = torch.tensor(reward_list, dtype=torch.float32)  # (L,)

    # Final cleanup: Replace any remaining NaN/Inf values with appropriate padding
    # Observations: replace NaN/Inf with padding value
    obs_long = torch.nan_to_num(obs_long, nan=OBS_PAD_VALUE, posinf=OBS_PAD_VALUE, neginf=OBS_PAD_VALUE)
    # Actions: replace NaN/Inf with padding value
    action_long = torch.nan_to_num(action_long, nan=ACTION_PAD_VALUE, posinf=ACTION_PAD_VALUE, neginf=ACTION_PAD_VALUE)
    # Rewards: replace NaN/Inf with padding value
    reward_long = torch.nan_to_num(reward_long, nan=REWARD_PAD_VALUE, posinf=REWARD_PAD_VALUE, neginf=REWARD_PAD_VALUE)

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
    p.add_argument("--future-window-minutes", type=int, default=180, 
                   help="Time window (minutes) for future CGM observations. Default: 180 (3 hours).")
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
                obs_long, action_long, reward_long = build_long_trajectory_from_record(
                    rec, 
                    future_window_minutes=args.future_window_minutes,
                )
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


