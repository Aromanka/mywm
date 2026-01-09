from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
import numpy as np
from tensordict import TensorDict  # type: ignore
from tqdm import tqdm

_HAS_TENSORDICT = True

# Add project root directory to path to import utils module
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.data_utils import xlife_metadata_extract

# Global configuration variables (will be set from command line arguments in main())
METADATA_DIM: int = 0
CGM_DIM: int = 0
ACTION_DIM: int = 0
PRED_DIM: int = 0
LABEL_LEN: int = 0
METADATA_PAD_VALUE: float = 0.0
CGM_PAD_VALUE: float = 0.0
ACTION_PAD_VALUE: float = 0.0
PRED_PAD_VALUE: float = 0.0
ACTION_DECAY_MINUTES: float = 0.0


ISO_TS = "%Y-%m-%dT%H:%M:%S"


def _parse_iso(ts: str) -> datetime:
    # CGM/heart_rate timestamps look like "2025-07-10T00:00:00"
    return datetime.strptime(ts, ISO_TS)


# def _parse_date(date_str: str) -> datetime.date:
#     return datetime.strptime(date_str, "%Y-%m-%d").date()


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


def normalize_time(dt: datetime) -> float:
    """
    Returns: Normalized time value in [0, 1]:
    """
    total_seconds = dt.hour * 3600 + dt.minute * 60 + dt.second
    # Normalize to [0, 1] where 86400 seconds (24 hours) = 1.0
    return total_seconds / 86400.0


def extract_metadata(metadata_dict: Dict[str, Any], metadata_dim: int = METADATA_DIM) -> torch.Tensor:
    """
    Args:
        metadata_dict: Dictionary from JSONL record's "metadata" field
        metadata_dim: Target dimension for metadata vector
    Returns:
        Tensor of shape (metadata_dim,) containing metadata features.
    """
    metadata_list = xlife_metadata_extract(metadata_dict)
    return torch.tensor(metadata_list, dtype=torch.float32)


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
class ExEvent:
    """
    Represents ONE exercise action (e.g., aerobic exercise, strength training, etc.).

    Attributes:
        ts: Datetime when the exercise was performed (date + time, e.g., "2025-07-11T12:36:00")
        vec: Action vector (ACTION_DIM dimensions) encoding the exercise's data
    """
    ts: datetime
    vec: torch.Tensor  # (ACTION_DIM,)


def action_vector_from_exercise(
    exercise_list: List[Any],
) -> torch.Tensor:
    """
    "2025-07-10": [
			[
				"2025-07-10",
				"起始时间hh:mm:ss",
				"结束时间hh:mm:ss",
				"碎片化运动"
			]
		],
		"2025-07-25": [
			[
				"2025-07-25",
				"19:11:00",
				"19:14:40",
				"腹肌/背肌训练",
				8,
				23,
				NaN,
				15,
				9.14
			]
		],
		"2025-07-27": [
			[
				"2025-07-27",
				"14:50:00",
				"15:22:00",
				"磁控车",
				"运动时间（有误差，不使用）",
				"距离",
				"速度",
				"坡度",
				"阻力",
				"能量消耗（cal）"
			],
			[
				"2025-07-27",
				"11:16:00",
				"11:21:00",
				"踢腿/勾腿训练",
				"档位",
				"重量",
				"组数",
				"次数",
				"能量消耗（cal）"
			]
		]
    """
    # Initialize action vector
    action_vec = []

    if not exercise_list or len(exercise_list) < 4:
        return torch.zeros(ACTION_DIM, dtype=torch.float32)

    affine_dict = {
        1: ["车", "跑步", "跳绳"],  # 有氧
        2: ["腿", "卧推", "肌"],  # 无氧
        3: ["碎", "标准"]   # 混合
    }

    # Convert exercise list to action vector
    try:
        ex_type = 3     # dim 0, default to mixed
        if len(exercise_list) > 3 and isinstance(exercise_list[3], str):
            ex_type_str = exercise_list[3]
            for ex_id, ex_namelists in affine_dict.items():
                flag = False
                for ex_name in ex_namelists:
                    if ex_name in ex_type_str:
                        ex_type = ex_id
                        flag = True
                        break
                if flag:
                    break
        action_vec.append(ex_type) # action[0]

        # Calculate duration from start and end time
        duration = 5.0  # default duration in minutes
        if len(exercise_list) > 2:
            start_time_str = str(exercise_list[1]).split('T')[-1] if isinstance(exercise_list[1], str) else None
            end_time_str = str(exercise_list[2]).split('T')[-1] if isinstance(exercise_list[2], str) else None

            if start_time_str and end_time_str:
                try:
                    # Parse time strings (format: "HH:MM:SS")
                    start_parts = start_time_str.split(':')
                    end_parts = end_time_str.split(':')
                    if len(start_parts) >= 2 and len(end_parts) >= 2:
                        start_hour = int(start_parts[0])
                        start_min = int(start_parts[1])
                        start_sec = int(start_parts[2]) if len(start_parts) > 2 else 0
                        end_hour = int(end_parts[0])
                        end_min = int(end_parts[1])
                        end_sec = int(end_parts[2]) if len(end_parts) > 2 else 0

                        start_total_sec = start_hour * 3600 + start_min * 60 + start_sec
                        end_total_sec = end_hour * 3600 + end_min * 60 + end_sec
                        duration = max((end_total_sec - start_total_sec) / 60.0, 5.0)
                except (ValueError, IndexError):
                    duration = 5.0
        action_vec.append(duration) # action[1]

        # Fill remaining action dimensions
        for i in range(2, ACTION_DIM-1):
            if i+1 < len(exercise_list):
                action_vec.append(_safe_float(exercise_list[i+1]))
            else:
                action_vec.append(-1.0)
        action_vec.append(0.0)  # Last dimension for decay value
    except (ValueError, TypeError, IndexError) as e:
        return torch.zeros(ACTION_DIM, dtype=torch.float32)

    # Ensure action_vec has exactly ACTION_DIM elements
    while len(action_vec) < ACTION_DIM:
        action_vec.append(0.0)
    action_vec = action_vec[:ACTION_DIM]

    action_vec = torch.tensor(action_vec, dtype=torch.float32)
    action_vec = torch.nan_to_num(action_vec, nan=ACTION_PAD_VALUE, posinf=ACTION_PAD_VALUE, neginf=ACTION_PAD_VALUE)
    return action_vec


def extract_exercise_events(
    ex_data: Dict[str, Any],
) -> List[ExEvent]:
    """
    "exercise_data": {
		"2025-07-10": [
			[
				"2025-07-10",
				"起始时间hh:mm:ss",
				"结束时间hh:mm:ss",
				"ex_type",
                etc....
			]
		],
        ...
    }
    Returns:
        List of ExEvent, each with:
        - ts: datetime of the exercise (date + time)
        - vec: action vector (ACTION_DIM dimensions) representing exercise data
    """
    events: List[ExEvent] = []
    if not isinstance(ex_data, dict):
        return events

    # Collect all exercises to process
    ex_to_process = []  # (day_str, exercise)
    for day_str, exs in ex_data.items():
        if not isinstance(exs, list):
            continue
        for ex in exs:  # ex: exercise list
            if not isinstance(ex, list):
                continue
            ex_to_process.append((day_str, ex))

    # Process exercises
    for day_str, ex in ex_to_process:
        if len(ex) < 2:
            continue
        try:
            # Extract start time from exercise list
            start_time_str = str(ex[1])
            # Remove 'T' prefix if present (e.g., "T19:11:00" -> "19:11:00")
            if 'T' in start_time_str:
                ptime = start_time_str.split('T')[-1]
            else:
                ptime = start_time_str

            # Parse datetime
            dt = datetime.strptime(f"{day_str}T{ptime}", ISO_TS)
            vec = action_vector_from_exercise(ex)

            # Only add event if vector is valid (not empty)
            if vec.numel() > 0:
                events.append(ExEvent(ts=dt, vec=vec))
        except (ValueError, IndexError, TypeError) as e:
            # Skip invalid exercise entries
            continue

    events.sort(key=lambda e: e.ts)
    return events


@dataclass(frozen=True)
class MealEvent:
    """
    Represents ONE meal action (e.g., breakfast "B", lunch "L", or dinner "D").

    Attributes:
        ts: Datetime when the meal was consumed (date + time, e.g., "2025-07-11T12:36:00")
        vec: Action vector (ACTION_DIM dimensions) encoding the meal's nutrition data
    """
    ts: datetime
    vec: torch.Tensor  # (ACTION_DIM,)


def action_vector_from_meal(
    food_items: List[Dict[str, Any]],
) -> torch.Tensor:
    """
    Extract action vector from ONE MEAL (e.g., "B", "L", or "D") using nutrition data.

    A meal is represented by summing up total_nutritions from all food items.

    Args:
        food_items: List of food items in the meal

    Returns:
        action_vector: (ACTION_DIM,) tensor - Sum of total_nutritions from all food items

    IMPORTANT: Must return exactly ACTION_DIM dimensions for all records.
    """
    # Initialize action vector with zeros
    action_vec = torch.zeros(ACTION_DIM, dtype=torch.float32)

    if not food_items:
        return action_vec

    # Sum up total_nutritions from all food items
    for item in food_items:
        total_nutritions = item.get("total_nutritions", [])
        if not isinstance(total_nutritions, list):
            continue

        # Convert nutrition list to tensor and sum
        try:
            nutrition_tensor = torch.tensor(total_nutritions, dtype=torch.float32)[2:]
            # Replace NaN/Inf in nutrition_tensor before adding to action_vec
            nutrition_tensor = torch.nan_to_num(nutrition_tensor, nan=0.0, posinf=0.0, neginf=0.0)
            # Ensure the tensor has the right length
            if nutrition_tensor.shape[0] <= ACTION_DIM:
                action_vec[:nutrition_tensor.shape[0]] += nutrition_tensor
            else:
                # If longer, truncate
                action_vec += nutrition_tensor[:ACTION_DIM]
        except (ValueError, TypeError) as e:
            # Skip invalid nutrition data
            continue

    # Replace NaN/Inf with padding value
    action_vec = torch.nan_to_num(action_vec, nan=ACTION_PAD_VALUE, posinf=ACTION_PAD_VALUE, neginf=ACTION_PAD_VALUE)

    return action_vec


def extract_food_events(
    food_data: Dict[str, Any],
) -> List[MealEvent]:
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

    Args:
        food_data: Food data dictionary

    Returns:
        List of MealEvent, each with:
        - ts: datetime of the meal (date + time)
        - vec: action vector (ACTION_DIM dimensions) representing nutrition data
    """
    events: List[MealEvent] = []
    if not isinstance(food_data, dict):
        return events

    # Collect all meals to process
    meals_to_process: List[Tuple[str, str, Dict[str, Any]]] = []  # (day_str, meal_name, meal)
    for day_str, meals in food_data.items():
        if not isinstance(meals, dict):
            continue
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
            meals_to_process.append((day_str, meal_name, meal))

    # Process meals
    for day_str, meal_name, meal in meals_to_process:
        t_str = meal.get("time", None)
        dt = datetime.strptime(f"{day_str}T{t_str}", ISO_TS)
        food_items = meal.get("food_items", []) or []

        # Convert this meal to an action vector using nutrition data
        try:
            vec = action_vector_from_meal(food_items)
        except Exception as e:
            error_msg = f"[ERROR] Failed to process meal {day_str} {meal_name} at {t_str}: {type(e).__name__}: {str(e)}"
            print(error_msg)
            traceback.print_exc()
            vec = torch.zeros(ACTION_DIM, dtype=torch.float32)

        events.append(MealEvent(ts=dt, vec=vec))

    events.sort(key=lambda e: e.ts)
    return events


def build_long_trajectory_from_record(
    record: Dict[str, Any],
    future_window_minutes: int = 180,
    pred_dim: int = PRED_DIM,
    label_len: int = LABEL_LEN,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build (metadata_long, obs_long, action_ex_long, action_fd_long, pred_long) from one JSONL line.

    Timeline:
    - Based on cgm_data sorted by timestamp.
    - Uses sliding window of size CGM_DIM to create obs_long.
    - If there are M_original CGM points, we create M = M_original - CGM_DIM + 1 windows.
    - Each window contains CGM_DIM consecutive CGM values.
    - Each window has a corresponding prediction following dataloader.py logic:
      - pred_i contains label_len overlapping values + pred_dim future values
      - pred_i = [cgm_vals[i+CGM_DIM-label_len], ..., cgm_vals[i+CGM_DIM-1], cgm_vals[i+CGM_DIM], ..., cgm_vals[i+CGM_DIM+pred_dim-1]]
    - L = M (each window corresponds to one prediction).

    Args:
        record: One JSONL record (dict)
        future_window_minutes: Time window for future CGM observations (unused, kept for compatibility)
        pred_dim: Dimension of prediction target (number of future CGM values to predict)
        label_len: Number of overlapping values in prediction (default: 0)

    Returns:
        metadata_long: (M, METADATA_DIM) - metadata vector for each window
        obs_long: (M, CGM_DIM, 2) - sliding window of observations for each window
                  - First feature: CGM values
                  - Second feature: normalized time (0-1, based on hour:minute:second)
        action_ex_long: (L, ACTION_DIM) - exercise action vectors for each window (L = M)
        action_fd_long: (L, ACTION_DIM) - food action vectors for each window (L = M)
        pred_long: (L, label_len + pred_dim, 1) - CGM values (prediction target) for each window
    """
    metadata_dict = record.get("metadata", {}) or {}
    cgm_data = record.get("cgm_data", []) or []
    sleep_data = record.get("sleep_data", {}) or {}
    steps_data = record.get("steps_data", {}) or {}
    heart_rate_data = record.get("heart_rate_data", {}) or {}
    exercise_data = record.get("exercise_data", {}) or {}
    food_data = record.get("food_data", {}) or {}
    subject_id = record.get("subject_id", None)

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
    # Need at least CGM_DIM points for the sliding window, plus pred_dim points for prediction
    # label_len overlapping values are included in the input window, so we don't need extra points for them
    min_pts_required = CGM_DIM + pred_dim
    if len(pts) < min_pts_required:
        raise ValueError(f"Need at least {min_pts_required} CGM points (CGM_DIM={CGM_DIM} + pred_dim={pred_dim}) to form sliding windows with predictions.")

    # Extract CGM values
    cgm_vals = [_safe_float(v) for (_, v) in pts]  # (M_original,)
    cgm_times = [t for (t, _) in pts]
    M_original = len(pts)

    # Build obs_long using sliding window of size CGM_DIM
    # Number of valid windows: M = M_original - CGM_DIM + 1
    M = M_original - min_pts_required + 1
    if M <= 0:
        raise ValueError(f"Not enough CGM points to form sliding windows: {M_original} points, need at least {CGM_DIM}")

    # Build obs_long: each row is a sliding window of CGM_DIM consecutive values
    # Feature dimension: (M, CGM_DIM, 2)
    #   - First feature (index 0): CGM values
    #   - Second feature (index 1): normalized time (0-1 based on hour:minute:second)
    obs_long = torch.zeros((M, CGM_DIM, 2), dtype=torch.float32)
    for i in range(M):
        # Window i contains cgm_vals[i:i+CGM_DIM] and cgm_times[i:i+CGM_DIM]
        window_vals = cgm_vals[i:i+CGM_DIM]
        window_times = cgm_times[i:i+CGM_DIM]

        # First feature: CGM values
        obs_long[i, :, 0] = torch.tensor(window_vals, dtype=torch.float32)

        # Second feature: normalized time (0-1)
        normalized_times = [normalize_time(dt) for dt in window_times]
        obs_long[i, :, 1] = torch.tensor(normalized_times, dtype=torch.float32)

    # L = M (each window corresponds to one prediction)
    L = M

    # Exercise events -> actions aligned to CGM intervals
    ex_events = extract_exercise_events(exercise_data)
    act_dim = ACTION_DIM
    print(f"[DEBUG] find {len(ex_events)} exercise events for subject {subject_id}.")

    # Food events -> actions aligned to CGM intervals
    fd_events = extract_food_events(food_data)
    print(f"[DEBUG] find {len(fd_events)} food events for subject {subject_id}.")

    # Build metadata vectors per window
    # Extract metadata once from the record (same for all timesteps, or can be time-varying)
    metadata_vec = extract_metadata(metadata_dict, metadata_dim=METADATA_DIM)
    metadata_long = metadata_vec.unsqueeze(0).repeat(M, 1)  # (M, METADATA_DIM)

    # Initialize action_long as zeros; we'll assign exercise and food vectors to their corresponding windows.
    action_ex_long = torch.zeros((L, act_dim), dtype=torch.float32)
    action_fd_long = torch.zeros((L, act_dim), dtype=torch.float32)

    # ========== Time Alignment: Exercises → CGM Windows ==========
    # Timeline structure with sliding windows:
    #   Window 0: [cgm_0, cgm_1, ..., cgm_{CGM_DIM-1}] -> pred: [cgm_{CGM_DIM}, ..., cgm_{CGM_DIM+pred_dim-1}]
    #   Window 1: [cgm_1, cgm_2, ..., cgm_{CGM_DIM}]   -> pred: [cgm_{CGM_DIM+1}, ..., cgm_{CGM_DIM+pred_dim}]
    #   ...
    #   Window i: [cgm_i, cgm_{i+1}, ..., cgm_{i+CGM_DIM-1}] -> pred: [cgm_{i+CGM_DIM}, ..., cgm_{i+CGM_DIM+pred_dim-1}]
    #
    # Each window i spans from cgm_times[i] to cgm_times[i+CGM_DIM-1]
    # The action a_i represents what happened during the window period [cgm_times[i], cgm_times[i+CGM_DIM-1]]
    # For each window, we find all exercises in [cgm_times[i], cgm_times[i+CGM_DIM-1]) and use the LAST one.
    #
    # Strategy: For each window, find the last exercise/food event that falls within the window period.
    valid_ex_events = np.zeros(len(ex_events))
    valid_fd_events = np.zeros(len(fd_events))

    if ex_events:
        # For each window i, find exercises in [cgm_times[i], cgm_times[i+CGM_DIM-1]]
        for i in range(L):
            window_start = cgm_times[i]
            window_end = cgm_times[i + CGM_DIM - 1]

            # Find all events in this window period
            events_in_window = []
            for idx, ev in enumerate(ex_events):
                valid_ex_events[idx] = 1
                if window_start <= ev.ts <= window_end:
                    events_in_window.append(ev)

            # If there are events in this window, use the last one (most recent)
            if events_in_window:
                last_event = events_in_window[-1]  # Last event in the window
                v = last_event.vec
                # 将v[-1]设置为min((window_end-last_event.ts).minutes()/ACTION_DECAY_MINUTES, 1)

                delta_minutes = (window_end - last_event.ts).total_seconds() / 60.0
                decay_value = delta_minutes / ACTION_DECAY_MINUTES
                if not _is_finite(decay_value):
                    decay_value = 1.0

                v = v.clone()
                # Ensure v has at least one element before accessing v[-1]
                if v.numel() > 0:
                    v[-1] = decay_value
                action_ex_long[i] = v.to(dtype=torch.float32)

    if fd_events:
        # For each window i, find food events in [cgm_times[i], cgm_times[i+CGM_DIM-1]]
        for i in range(L):
            window_start = cgm_times[i]
            window_end = cgm_times[i + CGM_DIM - 1]

            # Find all events in this window period
            events_in_window = []
            for idx, ev in enumerate(fd_events):
                valid_fd_events[idx] = 1
                if window_start <= ev.ts <= window_end:
                    events_in_window.append(ev)

            # If there are events in this window, use the last one (most recent)
            if events_in_window:
                last_event = events_in_window[-1]  # Last event in the window
                v = last_event.vec
                # 将v[-1]设置为min((window_end-last_event.ts).minutes()/ACTION_DECAY_MINUTES, 1)

                delta_minutes = (window_end - last_event.ts).total_seconds() / 60.0
                decay_value = delta_minutes / ACTION_DECAY_MINUTES
                if not _is_finite(decay_value):
                    decay_value = 1.0

                v = v.clone()
                # Ensure v has at least one element before accessing v[-1]
                if v.numel() > 0:
                    v[-1] = decay_value
                action_fd_long[i] = v.to(dtype=torch.float32)

    print(f"[DEBUG] find {valid_ex_events.sum()} valid exercise events for {subject_id}")
    print(f"[DEBUG] find {valid_fd_events.sum()} valid food events for {subject_id}")

    # ========== Prediction Target: Future CGM Values ==========
    # Following dataloader.py logic (lines 100-111):
    #   s_begin = i (input sequence start)
    #   s_end = i + CGM_DIM (input sequence end, seq_len = CGM_DIM)
    #   r_begin = s_end - label_len = i + CGM_DIM - label_len (output sequence start)
    #   r_end = r_begin + label_len + pred_dim = i + CGM_DIM + pred_dim (output sequence end)
    #   pred_i = cgm_vals[r_begin:r_end] = cgm_vals[i+CGM_DIM-label_len:i+CGM_DIM+pred_dim]
    #
    # This contains:
    #   - First label_len values: overlapping with input sequence (cgm_vals[i+CGM_DIM-label_len:i+CGM_DIM])
    #   - Next pred_dim values: future predictions (cgm_vals[i+CGM_DIM:i+CGM_DIM+pred_dim])
    pred_total_dim = label_len + pred_dim
    # Add feature dimension: (L, pred_total_dim, 1)
    pred_long = torch.full((L, pred_total_dim, 1), PRED_PAD_VALUE, dtype=torch.float32)
    for i in range(L):
        # r_begin = i + CGM_DIM - label_len
        # r_end = i + CGM_DIM + pred_dim
        for j in range(pred_total_dim):
            idx = i + CGM_DIM - label_len + j  # cgm_vals[i+CGM_DIM-label_len+j]
            if idx >= 0 and idx < len(cgm_vals):
                cgm_val = cgm_vals[idx]
                # Ensure value is finite
                if _is_finite(cgm_val):
                    pred_long[i, j, 0] = cgm_val
                else:
                    pred_long[i, j, 0] = PRED_PAD_VALUE
            else:
                # Out of bounds: use padding value
                pred_long[i, j, 0] = PRED_PAD_VALUE

    # Final cleanup: Replace any remaining NaN/Inf values with appropriate padding
    # Metadata: replace NaN/Inf with padding value
    metadata_long = torch.nan_to_num(metadata_long, nan=METADATA_PAD_VALUE, posinf=METADATA_PAD_VALUE, neginf=METADATA_PAD_VALUE)
    # Observations: replace NaN/Inf with padding value
    # For CGM feature (index 0): use CGM_PAD_VALUE
    # For time feature (index 1): use 0.0 as padding (midnight)
    obs_long[:, :, 0] = torch.nan_to_num(obs_long[:, :, 0], nan=CGM_PAD_VALUE, posinf=CGM_PAD_VALUE, neginf=CGM_PAD_VALUE)
    obs_long[:, :, 1] = torch.nan_to_num(obs_long[:, :, 1], nan=0.0, posinf=0.0, neginf=0.0)
    # Actions: replace NaN/Inf with padding value
    action_ex_long = torch.nan_to_num(action_ex_long, nan=ACTION_PAD_VALUE, posinf=ACTION_PAD_VALUE, neginf=ACTION_PAD_VALUE)
    action_fd_long = torch.nan_to_num(action_fd_long, nan=ACTION_PAD_VALUE, posinf=ACTION_PAD_VALUE, neginf=ACTION_PAD_VALUE)
    # Predictions: replace NaN/Inf with padding value
    pred_long = torch.nan_to_num(pred_long, nan=PRED_PAD_VALUE, posinf=PRED_PAD_VALUE, neginf=PRED_PAD_VALUE)

    return metadata_long, obs_long, action_ex_long, action_fd_long, pred_long


def _is_td(obj: Any) -> bool:
    return _HAS_TENSORDICT and isinstance(obj, TensorDict)  # type: ignore[arg-type]


def _keys(obj: Any) -> List[str]:
    return list(obj.keys())


def _get(obj: Any, k: str) -> torch.Tensor:
    return obj[k]


def chunk_long_trajectory_with_metadata_cgm(
    *,
    metadata_long: torch.Tensor,  # (M, metadata_dim)
    cgm_long: torch.Tensor,  # (M, cgm_dim, 2) - obs_long with 2 features (CGM + time)
    action_ex_long: torch.Tensor,  # (L, act_dim)
    action_fd_long: torch.Tensor,  # (L, act_dim)
    pred_long: torch.Tensor,  # (L, pred_total_dim, 1) where pred_total_dim = label_len + pred_dim
    chunk_transitions: int,
    stride: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Union["TensorDict", Dict[str, torch.Tensor]]:
    """
    Convert a single continuous trajectory into samples (one per time point).
    Each time point becomes an independent sample.

    Output TensorDict keys and shapes:
    - metadata: (N, metadata_dim) float32
    - obs:      (N, cgm_dim, 2) float32
                - First feature: CGM values
                - Second feature: normalized time (0-1)
    - action_ex: (N, act_dim) float32
    - action_fd: (N, act_dim) float32
    - pred:     (N, pred_total_dim, 1) float32
                where pred_total_dim = label_len + pred_dim

    Where:
    - M = number of windows in the long trajectory (each window is a sliding window of CGM_DIM values)
    - L = M = number of windows (each window corresponds to one prediction)
    - N = M = L (each time point is one sample)
    - pred_total_dim = label_len + pred_dim (prediction includes overlapping + future values)
    """
    # chunk_transitions and stride are kept for compatibility but not used
    # Each time point becomes an independent sample

    metadata_long = torch.as_tensor(metadata_long)
    cgm_long = torch.as_tensor(cgm_long)
    action_ex_long = torch.as_tensor(action_ex_long)
    action_fd_long = torch.as_tensor(action_fd_long)
    pred_long = torch.as_tensor(pred_long)

    if metadata_long.ndim != 2:
        raise ValueError(f"metadata must be 2D (M, metadata_dim). Got {tuple(metadata_long.shape)}")
    if cgm_long.ndim != 3:
        raise ValueError(f"obs must be 3D (M, cgm_dim, 2). Got {tuple(cgm_long.shape)}")
    if action_ex_long.ndim != 2:
        raise ValueError(f"action_ex must be 2D (L, act_dim). Got {tuple(action_ex_long.shape)}")
    if action_fd_long.ndim != 2:
        raise ValueError(f"action_fd must be 2D (L, act_dim). Got {tuple(action_fd_long.shape)}")
    if pred_long.ndim != 3:
        raise ValueError(f"pred must be 3D (L, pred_total_dim, 1). Got {tuple(pred_long.shape)}")

    M, metadata_dim = metadata_long.shape
    M_obs, cgm_dim, obs_feat = cgm_long.shape
    L, act_dim = action_ex_long.shape
    L_fd, act_dim_fd = action_fd_long.shape

    if obs_feat != 2:
        raise ValueError(f"obs feature dimension must be 2 (CGM + time). Got {obs_feat}")

    if M != M_obs:
        raise ValueError(f"metadata length M={M} must match obs length M={M_obs}")
    if M != L:
        raise ValueError(f"Expected metadata/obs length M to match action_ex length L (each window has one action and one prediction): M={M}, L={L}")
    if L != L_fd:
        raise ValueError(f"action_ex and action_fd must have the same length: action_ex={L}, action_fd={L_fd}")
    if act_dim != act_dim_fd:
        raise ValueError(f"action_ex and action_fd must have the same action dimension: action_ex={act_dim}, action_fd={act_dim_fd}")
    if pred_long.shape[0] != L:
        raise ValueError(f"Expected pred length L to match action length L: pred={pred_long.shape[0]}, action={L}")
    if pred_long.shape[2] != 1:
        raise ValueError(f"pred feature dimension must be 1. Got {pred_long.shape[2]}")
    pred_total_dim = pred_long.shape[1]

    # N = M = L (each time point is one sample)
    N = M

    if device is None:
        device = metadata_long.device

    # Direct assignment: each time point is one sample
    metadata = metadata_long.to(device=device, dtype=torch.float32)  # (N, metadata_dim)
    obs = cgm_long.to(device=device, dtype=torch.float32)  # (N, cgm_dim, 2)
    action_ex = action_ex_long.to(device=device, dtype=torch.float32)  # (N, act_dim)
    action_fd = action_fd_long.to(device=device, dtype=torch.float32)  # (N, act_dim)
    pred = pred_long.to(device=device, dtype=torch.float32)  # (N, pred_total_dim, 1)

    # Final safety check: ensure no NaN values
    if torch.isnan(action_ex).any():
        raise ValueError(f"action_ex data contains NaN values")
    if torch.isnan(action_fd).any():
        raise ValueError(f"action_fd data contains NaN values")

    data: Dict[str, Any] = {
        "metadata": metadata,
        "obs": obs,
        "action_ex": action_ex,
        "action_fd": action_fd,
        "pred": pred,
    }
    if _HAS_TENSORDICT:
        return TensorDict(data, batch_size=[N])  # type: ignore[misc]
    # Fallback: return a plain dict
    data["_batch_size"] = torch.tensor([N], dtype=torch.int64)
    return data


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
    # Declare global variables at the start of the function
    global METADATA_DIM, CGM_DIM, ACTION_DIM, PRED_DIM, LABEL_LEN
    global METADATA_PAD_VALUE, CGM_PAD_VALUE, ACTION_PAD_VALUE, PRED_PAD_VALUE
    global ACTION_DECAY_MINUTES

    p = argparse.ArgumentParser()
    p.add_argument("--input-jsonl", required=True, help="Input JSONL file path")
    p.add_argument("--output-pt", required=True, help="Output PyTorch dataset file path")
    p.add_argument("--chunk-transitions", type=int, required=True, help="K transitions per chunk episode.")
    p.add_argument("--stride", type=int, default=None, help="Stride between chunks (default=K).")
    p.add_argument("--future-window-minutes", type=int, default=180,
                   help="Time window (minutes) for future CGM observations. Default: 180 (3 hours).")
    p.add_argument("--max-lines", type=int, default=None, help="Optional limit for debugging.")

    # Configuration parameters (all required)
    p.add_argument("--metadata-dim", type=int, required=True, help="Dimension of metadata vector")
    p.add_argument("--cgm-dim", type=int, required=True, help="Dimension of CGM observation window")
    p.add_argument("--action-dim", type=int, required=True, help="Dimension of action vector")
    p.add_argument("--action-decay", type=int, required=True, help="Action decay minutes")
    p.add_argument("--pred-dim", type=int, required=True, help="Dimension of prediction target (number of future CGM values)")
    p.add_argument("--label-len", type=int, default=0, help="Number of overlapping values in prediction (label length). Default: 0")
    p.add_argument("--metadata-pad-value", type=float, required=True, help="Padding value for metadata")
    p.add_argument("--cgm-pad-value", type=float, required=True, help="Padding value for CGM data")
    p.add_argument("--action-pad-value", type=float, required=True, help="Padding value for action data")
    p.add_argument("--pred-pad-value", type=float, required=True, help="Padding value for prediction data")

    args = p.parse_args(list(argv) if argv is not None else None)

    # Set global variables from command line arguments
    METADATA_DIM = args.metadata_dim
    CGM_DIM = args.cgm_dim
    ACTION_DIM = args.action_dim
    PRED_DIM = args.pred_dim
    LABEL_LEN = args.label_len
    METADATA_PAD_VALUE = args.metadata_pad_value
    CGM_PAD_VALUE = args.cgm_pad_value
    ACTION_PAD_VALUE = args.action_pad_value
    PRED_PAD_VALUE = args.pred_pad_value
    ACTION_DECAY_MINUTES = args.action_decay

    episodes: List[TensorDict] = []
    bad = 0
    total = 0

    # Count total lines first for progress bar
    total_lines = 0
    if args.max_lines is None:
        with open(args.input_jsonl, "r", encoding="utf-8") as f:
            total_lines = sum(1 for line in f if line.strip())
    else:
        total_lines = args.max_lines

    with open(args.input_jsonl, "r", encoding="utf-8") as f:
        # Create progress bar
        pbar = tqdm(
            total=total_lines,
            desc="Processing records",
            unit="record"
        )

        for line_idx, line in enumerate(f):
            if args.max_lines is not None and line_idx >= args.max_lines:
                break
            line = line.strip()
            if not line:
                continue
            total += 1
            pbar.update(1)  # Update progress bar for each processed record
            # try:
            rec = json.loads(line)
            try:
                metadata_long, obs_long, action_ex_long, action_fd_long, pred_long = build_long_trajectory_from_record(
                    rec,
                    future_window_minutes=args.future_window_minutes,
                    pred_dim=PRED_DIM,  # Use the (possibly overridden) PRED_DIM value
                    label_len=LABEL_LEN,  # Use the (possibly overridden) LABEL_LEN value
                )
                print(f"metadata_long.shape = {metadata_long.shape}")
                print(f"obs_long.shape = {obs_long.shape}")
                print(f"action_ex_long.shape = {action_ex_long.shape}")
                print(f"action_fd_long.shape = {action_fd_long.shape}")
                print(f"pred_long.shape = {pred_long.shape}")
                input(f"#go on:")
                td_eps = chunk_long_trajectory_with_metadata_cgm(
                    metadata_long=metadata_long,
                    cgm_long=obs_long,  # Note: parameter name is cgm_long but it's actually obs_long now
                    action_ex_long=action_ex_long,
                    action_fd_long=action_fd_long,
                    pred_long=pred_long,
                    chunk_transitions=args.chunk_transitions,
                    stride=args.stride,
                    device=torch.device("cpu"),
                )
                episodes.append(td_eps)

                # Update progress bar description
                pbar.set_description(f"Processing records | {total} records processed")

            except Exception as e:
                bad += 1
                print(f"[WARN] skip line {line_idx}: {e}")

        pbar.close()

    if bad:
        print(f"Skipped {bad}/{total} lines due to parse/validation errors.")
    dataset = _concat_episode_batches(episodes)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_pt)), exist_ok=True)
    torch.save(dataset, args.output_pt)
    print(f"Saved dataset: {args.output_pt}")
    print(f"Keys: {list(dataset.keys())}")
    print(
        f"metadata: {tuple(dataset['metadata'].shape)} "
        f"obs: {tuple(dataset['obs'].shape)} "
        f"action_ex: {tuple(dataset['action_ex'].shape)} "
        f"action_fd: {tuple(dataset['action_fd'].shape)} "
        f"pred: {tuple(dataset['pred'].shape)}"
    )
    if not _HAS_TENSORDICT:
        print("NOTE: tensordict is not installed; saved a dict-of-tensors fallback. Training requires TensorDict.")


if __name__ == "__main__":
    main()