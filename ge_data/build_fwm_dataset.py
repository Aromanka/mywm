"""
Convert JSONL trajectories (one full trajectory per line) into the TensorDict
episode format described in `mywm/DATA_FORMAT.md`.

Schema reference:
- `mywm/data/字段解释_v16.json`

User requirements implemented:
- **state / observation** (STATE_DIM=dynamic): Each observation contains FUTURE CGM values within 
  a time window (default 3 hours = 180 minutes). 
  - obs[i] = [cgm_i, cgmt_{i+1}, ..., cgm_{i+k}, -1, -1, ...] where all cgm points fall within 
    the time window [timestamp_i, timestamp_i + future_window_minutes].
  - Padded with -1 if fewer CGM points available (e.g., at trajectory end).
  - STATE_DIM is inferred from median CGM sampling interval and future_window_minutes.
  - TODO: Optionally append other features (metadata, sleep, steps, heart_rate) after CGM sequence.
  
- **action** (ACTION_DIM=256): Each MEAL ("B"=breakfast, "L"=lunch, "D"=dinner) is ONE action.
  Encoded as VAE latent vector (256-dim) from food images + prompt.
  Food images are resized to 512x512 before encoding.
  If a meal has multiple food_items with images, all images are encoded together.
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
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from tensordict import TensorDict  # type: ignore
from PIL import Image
try:
    from tqdm import tqdm
except ImportError:
    # Fallback if tqdm is not available
    def tqdm(iterable, *args, **kwargs):
        return iterable

_HAS_TENSORDICT = True

from prepare_long_trajectories import chunk_long_trajectory_to_episodes

# Import food encoder modules
# Add project root directory to path to import food_encoder module
# build_fwm_dataset.py is in ge_data/, so we need to go up one level to project root
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from food_encoder import ImageEncoder, SAVED_SFT_PATH, VAE_CHECKPOINT_PATH, VAE_CONFIG_PATH  # type: ignore


ISO_TS = "%Y-%m-%dT%H:%M:%S"

# ========== Fixed Dimensions for State/Action Vectors ==========
# These must be constant across all JSONL records to enable batching.

# STATE_DIM: Dimension of observation vector at each timestep
# Will be computed dynamically based on future_window_minutes and CGM sampling rate.
# Observation = [cgm_current, cgm_current+1, ..., cgm_current+k] where all points within future window.
# Padded with -1 if fewer points available.
STATE_DIM = None  # Set during runtime based on data

# ACTION_DIM: Dimension of meal action vector
# Corresponds to VAE latent code (256-dim) from food images + prompt.
# Each meal ("B"=breakfast, "L"=lunch, "D"=dinner) is encoded as a 256-dim VAE latent vector.
ACTION_DIM = 256  # VAE latent_dim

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


def resize_image_to_512x512(image_path: str, output_path: Optional[str] = None) -> str:
    """
    Resize image to 512x512 (keeping aspect ratio) and save.
    
    Args:
        image_path: Input image path
        output_path: Output image path. If None, creates a temporary file.
    
    Returns:
        Path to the resized image
    """
    if output_path is None:
        # Create temporary file
        temp_dir = tempfile.gettempdir()
        base_name = os.path.basename(image_path)
        name, ext = os.path.splitext(base_name)
        output_path = os.path.join(temp_dir, f"resized_{name}_{os.getpid()}{ext}")
    
    try:
        with Image.open(image_path) as img:
            # Convert to RGB if needed
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Resize keeping aspect ratio (thumbnail)
            img.thumbnail((512, 512), Image.Resampling.LANCZOS)
            
            # Create a new 512x512 image with white background
            new_img = Image.new('RGB', (512, 512), (255, 255, 255))
            
            # Paste resized image in the center
            paste_x = (512 - img.width) // 2
            paste_y = (512 - img.height) // 2
            new_img.paste(img, (paste_x, paste_y))
            
            # Save
            new_img.save(output_path, quality=95, optimize=True)
            return output_path
    except Exception as e:
        raise ValueError(f"Failed to resize image {image_path}: {e}")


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
        vec: Action vector (ACTION_DIM=256 dimensions) encoding the meal's VAE latent code
        image_paths: List of image paths associated with this meal (for debugging/logging)
    """
    ts: datetime
    vec: torch.Tensor  # (ACTION_DIM,)
    image_paths: List[str]  # For reference/debugging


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


def action_vector_from_meal(
    food_items: List[Dict[str, Any]],
    image_encoder: Optional[ImageEncoder] = None,
    temp_dir: Optional[str] = None,
    encoding_stats: Optional[Dict[str, Any]] = None,
) -> Tuple[torch.Tensor, List[str]]:
    """
    Extract action vector from ONE MEAL (e.g., "B", "L", or "D") using VAE encoding.
    
    A meal is represented by its VAE latent code (256-dim vector) from food images + prompt.
    
    Args:
        food_items: List of food items in the meal
        image_encoder: ImageEncoder instance for encoding images (if None, returns zero vector)
        temp_dir: Temporary directory for resized images (if None, uses system temp)
    
    Returns:
        Tuple of (action_vector, image_paths):
        - action_vector: (ACTION_DIM=256,) tensor - VAE latent code
        - image_paths: List of image paths used for encoding
    
    IMPORTANT: Must return exactly ACTION_DIM dimensions for all records.
    """
    if image_encoder is None:
        # Return zero vector if encoder not available
        print("No image encoder available, returning zero vector")
        return torch.zeros(ACTION_DIM, dtype=torch.float32), []
    
    # Collect all image paths from food_items
    image_paths: List[str] = []
    for item in food_items or []:
        # Try multiple possible field names for image paths
        img_path = item.get("img_path") or item.get("image_path") or item.get("img_paths")
        if isinstance(img_path, str):
            if os.path.exists(img_path):
                image_paths.append(img_path)
        elif isinstance(img_path, list):
            for path in img_path:
                if isinstance(path, str) and os.path.exists(path):
                    image_paths.append(path)
        print(f"Image Path: {image_paths}, img_path: {img_path}")
        print("food_items")
        print(food_items)
        print("item")
        print(item)
    
    if not image_paths:
        # No images available, return zero vector
        # print(f"No images available: {img_path}")
        return torch.zeros(ACTION_DIM, dtype=torch.float32), []

    print(f"Images Available: {image_paths}")
    
    # Resize images to 512x512
    resized_paths: List[str] = []
    if temp_dir is None:
        temp_dir = tempfile.gettempdir()
    
    for img_path in image_paths:
        try:
            # Create unique temp file name
            base_name = os.path.basename(img_path)
            name, ext = os.path.splitext(base_name)
            temp_path = os.path.join(temp_dir, f"resized_{name}_{os.getpid()}_{len(resized_paths)}{ext}")
            resized_path = resize_image_to_512x512(img_path, temp_path)
            resized_paths.append(resized_path)
        except Exception as e:
            print(f"[WARN] Failed to resize image {img_path}: {e}")
            # Skip this image
            continue
    
    if not resized_paths:
        # All images failed to resize, return zero vector
        print("All images failed to resize, returning zero vector")
        return torch.zeros(ACTION_DIM, dtype=torch.float32), image_paths
    
    # Encode images using VAE
    try:
        encode_start_time = time.time()
        with torch.no_grad():
            latent_code = image_encoder.encode_images(resized_paths, return_mu_logvar=False)
            # latent_code shape: [batch_size, latent_dim]
            # For a single meal, batch_size should be 1
            if latent_code.shape[0] == 1:
                action_vec = latent_code[0]  # [latent_dim]
            else:
                # If multiple images, average them
                action_vec = latent_code.mean(dim=0)  # [latent_dim]
            
            # Ensure correct shape and dtype
            if action_vec.shape[0] != ACTION_DIM:
                # Pad or truncate if needed
                out = torch.zeros(ACTION_DIM, dtype=torch.float32)
                n = min(action_vec.shape[0], ACTION_DIM)
                out[:n] = action_vec[:n]
                action_vec = out
            else:
                action_vec = action_vec.to(dtype=torch.float32)
            
            # Replace NaN/Inf with padding value
            action_vec = torch.nan_to_num(action_vec, nan=ACTION_PAD_VALUE, posinf=ACTION_PAD_VALUE, neginf=ACTION_PAD_VALUE)
        
        # Update encoding statistics
        encode_time = time.time() - encode_start_time
        if encoding_stats is not None:
            encoding_stats['count'] = encoding_stats.get('count', 0) + 1
            encoding_stats['total_time'] = encoding_stats.get('total_time', 0.0) + encode_time
            encoding_stats['avg_time'] = encoding_stats['total_time'] / encoding_stats['count']
            
            # Calculate mean value of latent vector (average across all dimensions)
            latent_mean = action_vec.mean().item()
            encoding_stats['total_latent_mean'] = encoding_stats.get('total_latent_mean', 0.0) + latent_mean
            encoding_stats['avg_latent_mean'] = encoding_stats['total_latent_mean'] / encoding_stats['count']
        
        print(f"Encoding successful, returning action vector: {action_vec.shape}")
        return action_vec, image_paths
    except Exception as e:
        print(f"[WARN] Failed to encode images: {e}")
        return torch.zeros(ACTION_DIM, dtype=torch.float32), image_paths


def extract_food_events(
    food_data: Dict[str, Any],
    image_encoder: Optional[ImageEncoder] = None,
    temp_dir: Optional[str] = None,
    encoding_stats: Optional[Dict[str, Any]] = None,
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
        image_encoder: ImageEncoder instance for encoding images
        temp_dir: Temporary directory for resized images
    
    Returns:
        List of MealEvent, each with:
        - ts: datetime of the meal (date + time)
        - vec: action vector (ACTION_DIM=256 dimensions) representing VAE latent code
        - image_paths: List of image paths used for encoding
    """
    events: List[MealEvent] = []
    if not isinstance(food_data, dict):
        return events

    # Collect all meals to process first (for progress bar)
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
    
    # Process meals with progress bar
    total_mean = 0.0
    count = 0
    pbar = tqdm(meals_to_process, desc="Encoding meals | mean: 0.0000", unit="meal")
    
    for day_str, meal_name, meal in pbar:
        t_str = meal.get("time", None)
        dt = datetime.strptime(f"{day_str}T{t_str}", ISO_TS)
        food_items = meal.get("food_items", []) or []
        
        # Convert this meal to an action vector using VAE encoding
        try:
            vec, image_paths = action_vector_from_meal(food_items, image_encoder, temp_dir, encoding_stats)
        except Exception as e:
            # Debug: Show detailed error information
            error_msg = f"[ERROR] Failed to encode meal {day_str} {meal_name} at {t_str}: {type(e).__name__}: {str(e)}"
            print(error_msg)
            # Print traceback for debugging
            traceback.print_exc()
            # Use zero vector as fallback
            vec = torch.zeros(ACTION_DIM, dtype=torch.float32)
            image_paths = []
        
        # Calculate mean of encoding result
        vec_mean = vec.mean().item() if vec.numel() > 0 else 0.0
        total_mean = (total_mean * count + vec_mean) / (count + 1)
        count += 1
        
        # Update progress bar description with current mean
        pbar.set_description(f"Encoding meals | mean: {total_mean:.4f}")
        
        events.append(MealEvent(ts=dt, vec=vec, image_paths=image_paths))
    
    pbar.close()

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
    image_encoder: Optional[ImageEncoder] = None,
    temp_dir: Optional[str] = None,
    encoding_stats: Optional[Dict[str, Any]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build (obs_long, action_long, reward_long) from one JSONL line.

    Timeline:
    - Based on cgm_data sorted by timestamp.
    - obs_long length M, transitions L=M-1.
    
    Args:
        record: One JSONL record (dict)
        future_window_minutes: Time window for future CGM observations (default 3 hours = 180 min)
        image_encoder: ImageEncoder instance for encoding food images
        temp_dir: Temporary directory for resized images
    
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
    events = extract_food_events(food_data, image_encoder=image_encoder, temp_dir=temp_dir, encoding_stats=encoding_stats)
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
    # For each CGM interval i, we find all meals in [cgm_i, cgm_{i+1}) and use the LAST one.
    #
    # Strategy: For each CGM interval, find the last meal event that falls within it.
    if events:
        cgm_times = [t for (t, _) in pts]
        # For each CGM interval [cgm_i, cgm_{i+1}), find the last meal event within it
        for i in range(L):
            interval_start = cgm_times[i]
            interval_end = cgm_times[i + 1]
            
            # Find all events in this interval
            events_in_interval = []
            for ev in events:
                if interval_start <= ev.ts < interval_end:
                    events_in_interval.append(ev)
            
            # If there are events in this interval, use the last one (most recent)
            if events_in_interval:
                last_event = events_in_interval[-1]  # Last event in the interval
                v = last_event.vec
                if v.numel() < act_dim:
                    # Should not happen if action_vector_from_meal always returns ACTION_DIM
                    tmp = torch.zeros((act_dim,), dtype=torch.float32)
                    tmp[: v.numel()] = v
                    v = tmp
                # Assign the last meal vector to this CGM interval
                action_long[i] = v.to(dtype=torch.float32)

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
    # Debug: Output current directory and path information
    print("=" * 80)
    print("DEBUG: Path Information")
    print("=" * 80)
    print(f"Current working directory (os.getcwd()): {os.getcwd()}")
    print(f"Script file path (__file__): {__file__}")
    print(f"Script absolute path: {os.path.abspath(__file__)}")
    print(f"Script directory: {os.path.dirname(os.path.abspath(__file__))}")
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(f"Project root directory: {project_root}")
    print(f"Food encoder directory: {os.path.join(project_root, 'food_encoder')}")
    print(f"Food encoder exists: {os.path.exists(os.path.join(project_root, 'food_encoder'))}")
    print(f"Food encoder __init__.py exists: {os.path.exists(os.path.join(project_root, 'food_encoder', '__init__.py'))}")
    print(f"sys.path (first 5 entries): {sys.path[:5]}")
    print("=" * 80)
    print()
    
    p = argparse.ArgumentParser()
    p.add_argument("--input-jsonl", required=True)
    p.add_argument("--output-pt", required=True)
    p.add_argument("--chunk-transitions", type=int, required=True, help="K transitions per chunk episode.")
    p.add_argument("--stride", type=int, default=None, help="Stride between chunks (default=K).")
    p.add_argument("--future-window-minutes", type=int, default=180, 
                   help="Time window (minutes) for future CGM observations. Default: 180 (3 hours).")
    p.add_argument("--max-lines", type=int, default=None, help="Optional limit for debugging.")
    p.add_argument("--vision-model", type=str, default=SAVED_SFT_PATH,
                   help="Path to vision model for image encoding.")
    p.add_argument("--vae-config", type=str, default=VAE_CONFIG_PATH,
                   help="Path to VAE config file.")
    p.add_argument("--vae-checkpoint", type=str, default=VAE_CHECKPOINT_PATH,
                   help="Path to VAE checkpoint file.")
    p.add_argument("--device", type=str, default=None,
                   help="Device for image encoding (cuda/cpu). Default: auto-detect.")
    p.add_argument("--temp-dir", type=str, default=None,
                   help="Temporary directory for resized images. Default: system temp.")
    args = p.parse_args(list(argv) if argv is not None else None)

    # Initialize image encoder
    print("Initializing ImageEncoder...")
    try:
        image_encoder = ImageEncoder(
            vision_model_path=args.vision_model,
            vae_config_path=args.vae_config,
            vae_checkpoint_path=args.vae_checkpoint,
            device=args.device
        )
        print("ImageEncoder initialized successfully!")
    except Exception as e:
        print(f"[WARN] Failed to initialize ImageEncoder: {e}")
        print("[WARN] Will use zero vectors for actions (no image encoding).")
        image_encoder = None
    
    # Setup temp directory
    temp_dir = args.temp_dir
    if temp_dir is not None:
        os.makedirs(temp_dir, exist_ok=True)
    
    episodes: List[TensorDict] = []
    bad = 0
    total = 0
    
    # Statistics for encoding progress tracking
    encoding_stats: Dict[str, Any] = {
        'count': 0, 
        'total_time': 0.0, 
        'avg_time': 0.0,
        'total_latent_mean': 0.0,
        'avg_latent_mean': 0.0
    }
    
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
            try:
                rec = json.loads(line)
                obs_long, action_long, reward_long = build_long_trajectory_from_record(
                    rec, 
                    future_window_minutes=args.future_window_minutes,
                    image_encoder=image_encoder,
                    temp_dir=temp_dir,
                    encoding_stats=encoding_stats if image_encoder is not None else None,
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
                
                # Update progress bar description with encoding stats
                if image_encoder is not None and encoding_stats['count'] > 0:
                    avg_latent_mean = encoding_stats['avg_latent_mean']
                    pbar.set_description(
                        f"Processing records | Encoding: {encoding_stats['count']} meals, "
                        f"avg: {avg_latent_mean:.4f}"
                    )
                else:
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
        f"obs: {tuple(dataset['obs'].shape)} action: {tuple(dataset['action'].shape)} reward: {tuple(dataset['reward'].shape)}"
    )
    if not _HAS_TENSORDICT:
        print("NOTE: tensordict is not installed; saved a dict-of-tensors fallback. Training requires TensorDict.")


if __name__ == "__main__":
    main()


