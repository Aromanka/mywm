"""
Convert JSONL trajectories (one full trajectory per line) into the TensorDict
episode format described in `mywm/DATA_FORMAT.md`.

Schema reference:
- `mywm/data/字段解释_v16.json`

User requirements implemented:
- **metadata** (METADATA_DIM=fixed): Each timestep contains metadata vector extracted from
  the JSONL record's "metadata" field. Currently returns zero tensor (placeholder).
  
- **cgm** (CGM_DIM=36): Each timestep contains a CGM vector of CGM_DIM dimensions.
  - cgm[i] = CGM vector at timestamp i (repeated from single CGM value)
  
- **action** (ACTION_DIM=256): Each MEAL ("B"=breakfast, "L"=lunch, "D"=dinner) is ONE action.
  Encoded as VAE latent vector (256-dim) from food images + prompt.
  Food images are resized to 512x512 before encoding.
  If a meal has multiple food_items with images, all images are encoded together.
  Meals are aligned to CGM intervals: meal at time t_meal goes into interval [cgm_i, cgm_{i+1})
  where cgm_i <= t_meal < cgm_{i+1}.
  
- **pred**: Aligned with actions (one prediction per transition/interval).
  pred = future CGM values (cgm_{t+1}, cgm_{t+2}, ..., cgm_{t+pred_dim}) after executing action at time t.
  This is the target for world model prediction. Dimension is configurable (default: 5).
  
- **exercise_data**: Ignored in current version.

Output:
- a single `.pt` file containing a TensorDict with keys: metadata, cgm, action, pred (term optional)
  shaped (N, T, ...), where:
  - N = number of chunks across all JSONL lines
  - T = chunk_transitions + 1 (e.g., 257 for chunk_transitions=256)
  - metadata: (N, T, METADATA_DIM)
  - cgm: (N, T, CGM_DIM)
  - action: (N, T, ACTION_DIM)
  - pred: (N, T, PRED_DIM)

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
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import yaml
import torch
from tensordict import TensorDict  # type: ignore
from PIL import Image
from tqdm import tqdm

_HAS_TENSORDICT = True

# Import food encoder modules
# Add project root directory to path to import food_encoder module
# build_fwm_dataset.py is in ge_data/, so we need to go up one level to project root
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from food_encoder import ImageEncoder, SAVED_SFT_PATH, VAE_CHECKPOINT_PATH, VAE_CONFIG_PATH  # type: ignore
from utils.data_utils import xlife_metadata_extract

def load_config_from_yaml(config_path: Optional[str] = None) -> Dict[str, Any]:
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    required_keys = [
        'METADATA_DIM', 'CGM_DIM', 'ACTION_DIM', 'PRED_DIM',
        'METADATA_PAD_VALUE', 'CGM_PAD_VALUE', 'ACTION_PAD_VALUE', 'PRED_PAD_VALUE'
    ]
    # label_len is optional, default to 0 if not present
    missing_keys = [key for key in required_keys if key not in config]
    if missing_keys:
        raise ValueError(f"Missing required config keys: {missing_keys}")
    return config


# Load configuration from YAML file
# Default config path is in project root
_default_config_path = os.path.join(project_root, 'config.yaml')
_config = load_config_from_yaml(_default_config_path)

# Extract configuration values (default values, can be overridden in main() if --config is provided)
METADATA_DIM = _config['METADATA_DIM']
CGM_DIM = _config['CGM_DIM']
ACTION_DIM = _config['ACTION_DIM']
PRED_DIM = _config['PRED_DIM']
METADATA_PAD_VALUE = _config['METADATA_PAD_VALUE']
CGM_PAD_VALUE = _config['CGM_PAD_VALUE']
ACTION_PAD_VALUE = _config['ACTION_PAD_VALUE']
PRED_PAD_VALUE = _config['PRED_PAD_VALUE']
# label_len is optional, default to 0
LABEL_LEN = _config.get('LABEL_LEN', 0)


ISO_TS = "%Y-%m-%dT%H:%M:%S"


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
        img_path = item.get("img_names")
        if isinstance(img_path, str):
            if os.path.exists(img_path):
                image_paths.append(img_path)
        elif isinstance(img_path, list):
            for path in img_path:
                if isinstance(path, str) and os.path.exists(path):
                    image_paths.append(path)
        # print(f"Image Path: {image_paths}, img_path: {img_path}")
        # print("food_items")
        # print(food_items)
        # print("item")
        # print(item)
    
    if not image_paths:
        # No images available, return zero vector
        # print(f"No images available: {img_path}")
        return torch.zeros(ACTION_DIM, dtype=torch.float32), []

    # print(f"Images Available: {image_paths}")
    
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
        
        # print(f"Encoding successful, returning action vector: {action_vec.shape}")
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
    # pbar = tqdm(meals_to_process, desc="Encoding meals | mean: 0.0000", unit="meal")
    # for day_str, meal_name, meal in pbar:
    for day_str, meal_name, meal in meals_to_process:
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
        events.append(MealEvent(ts=dt, vec=vec, image_paths=image_paths))        
        # Update progress bar description with current mean
        # pbar.set_description(f"Encoding meals | mean: {total_mean:.4f}")
    # pbar.close()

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
    pred_dim: int = PRED_DIM,
    label_len: int = LABEL_LEN,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build (metadata_long, cgm_long, action_long, pred_long) from one JSONL line.

    Timeline:
    - Based on cgm_data sorted by timestamp.
    - Uses sliding window of size CGM_DIM to create cgm_long.
    - If there are M_original CGM points, we create M = M_original - CGM_DIM + 1 windows.
    - Each window contains CGM_DIM consecutive CGM values.
    - Each window has a corresponding prediction following dataloader.py logic:
      - pred_i contains label_len overlapping values + pred_dim future values
      - pred_i = [cgm_vals[i+CGM_DIM-label_len], ..., cgm_vals[i+CGM_DIM-1], cgm_vals[i+CGM_DIM], ..., cgm_vals[i+CGM_DIM+pred_dim-1]]
    - L = M (each window corresponds to one prediction).
    
    Args:
        record: One JSONL record (dict)
        future_window_minutes: Time window for future CGM observations (unused, kept for compatibility)
        image_encoder: ImageEncoder instance for encoding food images
        temp_dir: Temporary directory for resized images
        encoding_stats: Optional dict to track encoding statistics
        pred_dim: Dimension of prediction target (number of future CGM values to predict)
        label_len: Number of overlapping values in prediction (default: 0)
    
    Returns:
        metadata_long: (M, METADATA_DIM) - metadata vector for each window
        cgm_long: (M, CGM_DIM) - sliding window of CGM values for each window
        action_long: (L, ACTION_DIM) - action vectors for each window (L = M)
        pred_long: (L, label_len + pred_dim) - CGM values (prediction target) for each window
    """
    metadata_dict = record.get("metadata", {}) or {}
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
    # Need at least CGM_DIM points for the sliding window, plus pred_dim points for prediction
    # label_len overlapping values are included in the input window, so we don't need extra points for them
    min_pts_required = CGM_DIM + pred_dim
    if len(pts) < min_pts_required:
        raise ValueError(f"Need at least {min_pts_required} CGM points (CGM_DIM={CGM_DIM} + pred_dim={pred_dim}) to form sliding windows with predictions.")

    # Extract CGM values
    cgm_vals = [_safe_float(v) for (_, v) in pts]  # (M_original,)
    cgm_times = [t for (t, _) in pts]
    M_original = len(pts)
    
    # Build cgm_long using sliding window of size CGM_DIM
    # Number of valid windows: M = M_original - CGM_DIM + 1
    M = M_original - min_pts_required + 1
    if M <= 0:
        raise ValueError(f"Not enough CGM points to form sliding windows: {M_original} points, need at least {CGM_DIM}")
    
    # Build cgm_long: each row is a sliding window of CGM_DIM consecutive values
    cgm_long = torch.zeros((M, CGM_DIM), dtype=torch.float32)
    for i in range(M):
        # Window i contains cgm_vals[i:i+CGM_DIM]
        window_vals = cgm_vals[i:i+CGM_DIM]
        cgm_long[i] = torch.tensor(window_vals, dtype=torch.float32)
    
    # L = M (each window corresponds to one prediction)
    L = M
    
    # Food events -> actions aligned to CGM intervals
    events = extract_food_events(food_data, image_encoder=image_encoder, temp_dir=temp_dir, encoding_stats=encoding_stats)
    act_dim = _infer_act_dim(events)

    # Build metadata vectors per window
    # Extract metadata once from the record (same for all timesteps, or can be time-varying)
    metadata_vec = extract_metadata(metadata_dict, metadata_dim=METADATA_DIM)
    metadata_long = metadata_vec.unsqueeze(0).repeat(M, 1)  # (M, METADATA_DIM)

    # Initialize action_long as zeros; we'll assign meal vectors to their corresponding windows.
    action_long = torch.zeros((L, act_dim), dtype=torch.float32)

    # ========== Time Alignment: Meals → CGM Windows ==========
    # Timeline structure with sliding windows:
    #   Window 0: [cgm_0, cgm_1, ..., cgm_{CGM_DIM-1}] -> pred: [cgm_{CGM_DIM}, ..., cgm_{CGM_DIM+pred_dim-1}]
    #   Window 1: [cgm_1, cgm_2, ..., cgm_{CGM_DIM}]   -> pred: [cgm_{CGM_DIM+1}, ..., cgm_{CGM_DIM+pred_dim}]
    #   ...
    #   Window i: [cgm_i, cgm_{i+1}, ..., cgm_{i+CGM_DIM-1}] -> pred: [cgm_{i+CGM_DIM}, ..., cgm_{i+CGM_DIM+pred_dim-1}]
    #
    # Each window i spans from cgm_times[i] to cgm_times[i+CGM_DIM-1]
    # The action a_i represents what happened during the window period [cgm_times[i], cgm_times[i+CGM_DIM-1]]
    # For each window, we find all meals in [cgm_times[i], cgm_times[i+CGM_DIM-1]) and use the LAST one.
    #
    # Strategy: For each window, find the last meal event that falls within the window period.
    if events:
        # For each window i, find meals in [cgm_times[i], cgm_times[i+CGM_DIM-1]]
        for i in range(L):
            window_start = cgm_times[i]
            window_end = cgm_times[i + CGM_DIM - 1]
            
            # Find all events in this window period
            events_in_window = []
            for ev in events:
                if window_start <= ev.ts <= window_end:
                    events_in_window.append(ev)
            
            # If there are events in this window, use the last one (most recent)
            if events_in_window:
                last_event = events_in_window[-1]  # Last event in the window
                v = last_event.vec
                if v.numel() < act_dim:
                    # Should not happen if action_vector_from_meal always returns ACTION_DIM
                    tmp = torch.zeros((act_dim,), dtype=torch.float32)
                    tmp[: v.numel()] = v
                    v = tmp
                # Assign the last meal vector to this window
                action_long[i] = v.to(dtype=torch.float32)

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
    pred_long = torch.full((L, pred_total_dim), PRED_PAD_VALUE, dtype=torch.float32)
    for i in range(L):
        # r_begin = i + CGM_DIM - label_len
        # r_end = i + CGM_DIM + pred_dim
        for j in range(pred_total_dim):
            idx = i + CGM_DIM - label_len + j  # cgm_vals[i+CGM_DIM-label_len+j]
            if idx >= 0 and idx < len(cgm_vals):
                cgm_val = cgm_vals[idx]
                # Ensure value is finite
                if _is_finite(cgm_val):
                    pred_long[i, j] = cgm_val
                else:
                    pred_long[i, j] = CGM_PAD_VALUE
            else:
                # Out of bounds: use padding value
                pred_long[i, j] = CGM_PAD_VALUE

    # Final cleanup: Replace any remaining NaN/Inf values with appropriate padding
    # Metadata: replace NaN/Inf with padding value
    metadata_long = torch.nan_to_num(metadata_long, nan=METADATA_PAD_VALUE, posinf=METADATA_PAD_VALUE, neginf=METADATA_PAD_VALUE)
    # CGM: replace NaN/Inf with padding value
    cgm_long = torch.nan_to_num(cgm_long, nan=CGM_PAD_VALUE, posinf=CGM_PAD_VALUE, neginf=CGM_PAD_VALUE)
    # Actions: replace NaN/Inf with padding value
    action_long = torch.nan_to_num(action_long, nan=ACTION_PAD_VALUE, posinf=ACTION_PAD_VALUE, neginf=ACTION_PAD_VALUE)
    # Predictions: replace NaN/Inf with padding value
    pred_long = torch.nan_to_num(pred_long, nan=PRED_PAD_VALUE, posinf=PRED_PAD_VALUE, neginf=PRED_PAD_VALUE)

    return metadata_long, cgm_long, action_long, pred_long


def _is_td(obj: Any) -> bool:
    return _HAS_TENSORDICT and isinstance(obj, TensorDict)  # type: ignore[arg-type]


def _keys(obj: Any) -> List[str]:
    return list(obj.keys())


def _get(obj: Any, k: str) -> torch.Tensor:
    return obj[k]


def chunk_long_trajectory_with_metadata_cgm(
    *,
    metadata_long: torch.Tensor,  # (M, metadata_dim)
    cgm_long: torch.Tensor,  # (M, cgm_dim)
    action_long: torch.Tensor,  # (L, act_dim)
    pred_long: torch.Tensor,  # (L, pred_total_dim) where pred_total_dim = label_len + pred_dim
    chunk_transitions: int,
    stride: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Union["TensorDict", Dict[str, torch.Tensor]]:
    """
    Convert a single continuous trajectory into a batch of fixed-length episode chunks.
    Similar to chunk_long_trajectory_to_episodes but handles metadata and cgm separately.

    Output TensorDict keys and shapes:
    - metadata: (N, T, metadata_dim) float32
    - cgm:      (N, T, cgm_dim) float32
    - action:   (N, T, act_dim) float32, with action[:,0]=NaN placeholder
    - pred:     (N, T, pred_total_dim) float32, with pred[:,0]=NaN placeholder
                where pred_total_dim = label_len + pred_dim

    Where:
    - M = number of windows in the long trajectory (each window is a sliding window of CGM_DIM values)
    - L = M = number of windows (each window corresponds to one prediction)
    - chunk_transitions = K (windows per chunk)
    - T = K + 1 (time steps per chunk, including placeholder at index 0)
    - N = number of chunks
    - pred_total_dim = label_len + pred_dim (prediction includes overlapping + future values)
    """
    if stride is None:
        stride = chunk_transitions
    if chunk_transitions <= 0:
        raise ValueError("chunk_transitions must be > 0")
    if stride <= 0:
        raise ValueError("stride must > 0")

    metadata_long = torch.as_tensor(metadata_long)
    cgm_long = torch.as_tensor(cgm_long)
    action_long = torch.as_tensor(action_long)
    pred_long = torch.as_tensor(pred_long)

    if metadata_long.ndim != 2:
        raise ValueError(f"metadata must be 2D (M, metadata_dim). Got {tuple(metadata_long.shape)}")
    if cgm_long.ndim != 2:
        raise ValueError(f"cgm must be 2D (M, cgm_dim). Got {tuple(cgm_long.shape)}")
    if action_long.ndim != 2:
        raise ValueError(f"action must be 2D (L, act_dim). Got {tuple(action_long.shape)}")
    if pred_long.ndim != 2:
        raise ValueError(f"pred must be 2D (L, pred_dim). Got {tuple(pred_long.shape)}")

    M, metadata_dim = metadata_long.shape
    M_cgm, cgm_dim = cgm_long.shape
    L, act_dim = action_long.shape
    
    if M != M_cgm:
        raise ValueError(f"metadata length M={M} must match cgm length M={M_cgm}")
    if M != L:
        raise ValueError(f"Expected metadata/cgm length M to match action length L (each window has one action and one prediction): M={M}, L={L}")
    if pred_long.shape[0] != L:
        raise ValueError(f"Expected pred length L to match action length L: pred={pred_long.shape[0]}, action={L}")
    pred_dim = pred_long.shape[1]

    K = chunk_transitions
    if L < K:
        raise ValueError(f"Long trajectory has only L={L} windows, but chunk_transitions={K}.")

    # Number of chunks such that s+K <= L
    num_chunks = 1 + (L - K) // stride
    T = K + 1

    if device is None:
        device = metadata_long.device

    metadata = torch.empty((num_chunks, T, metadata_dim), dtype=torch.float32, device=device)
    cgm = torch.empty((num_chunks, T, cgm_dim), dtype=torch.float32, device=device)
    action = torch.full((num_chunks, T, act_dim), float("nan"), dtype=torch.float32, device=device)
    pred = torch.full((num_chunks, T, pred_dim), float("nan"), dtype=torch.float32, device=device)

    # Fill chunks
    for i in range(num_chunks):
        s = i * stride
        # metadata and cgm: (K+1, ...)
        metadata_chunk = metadata_long[s : s + K + 1]
        cgm_chunk = cgm_long[s : s + K + 1]
        act_chunk = action_long[s : s + K]  # (K, act_dim) corresponds to transitions
        pred_chunk = pred_long[s : s + K]  # (K, pred_dim)

        if metadata_chunk.shape[0] != K + 1:
            # should not happen given num_chunks formula, but keep it safe
            break

        metadata[i] = metadata_chunk.to(device=device, dtype=torch.float32)
        cgm[i] = cgm_chunk.to(device=device, dtype=torch.float32)
        action[i, 1:] = act_chunk.to(device=device, dtype=torch.float32)
        pred[i, 1:] = pred_chunk.to(device=device, dtype=torch.float32)

    data: Dict[str, Any] = {
        "metadata": metadata,
        "cgm": cgm,
        "action": action,
        "pred": pred,
    }
    if _HAS_TENSORDICT:
        return TensorDict(data, batch_size=[num_chunks, T])  # type: ignore[misc]
    # Fallback: return a plain dict
    data["_batch_size"] = torch.tensor([num_chunks, T], dtype=torch.int64)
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
    
    # Store current PRED_DIM and LABEL_LEN values for help text (before they might be modified)
    current_pred_dim = PRED_DIM
    current_label_len = LABEL_LEN
    
    p = argparse.ArgumentParser()
    p.add_argument("--input-jsonl", required=True)
    p.add_argument("--output-pt", required=True)
    p.add_argument("--chunk-transitions", type=int, required=True, help="K transitions per chunk episode.")
    p.add_argument("--stride", type=int, default=None, help="Stride between chunks (default=K).")
    p.add_argument("--future-window-minutes", type=int, default=180, 
                   help="Time window (minutes) for future CGM observations. Default: 180 (3 hours).")
    p.add_argument("--max-lines", type=int, default=None, help="Optional limit for debugging.")
    p.add_argument("--config", type=str, default=None,
                   help=f"Path to YAML config file. Default: {_default_config_path}")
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
    p.add_argument("--pred-dim", type=int, default=None,
                   help=f"Dimension of prediction target (number of future CGM values). Default: from config ({current_pred_dim})")
    p.add_argument("--label-len", type=int, default=None,
                   help=f"Number of overlapping values in prediction (label length). Default: from config ({current_label_len})")
    args = p.parse_args(list(argv) if argv is not None else None)
    
    # Reload config if custom config path is provided
    if args.config is not None:
        _config = load_config_from_yaml(args.config)
        METADATA_DIM = _config['METADATA_DIM']
        CGM_DIM = _config['CGM_DIM']
        ACTION_DIM = _config['ACTION_DIM']
        PRED_DIM = _config['PRED_DIM']
        METADATA_PAD_VALUE = _config['METADATA_PAD_VALUE']
        CGM_PAD_VALUE = _config['CGM_PAD_VALUE']
        ACTION_PAD_VALUE = _config['ACTION_PAD_VALUE']
        PRED_PAD_VALUE = _config['PRED_PAD_VALUE']
        LABEL_LEN = _config.get('LABEL_LEN', 0)  # Optional, default to 0
        print(f"Loaded configuration from: {args.config}")
    
    # Override PRED_DIM if explicitly provided via command line
    if args.pred_dim is not None:
        PRED_DIM = args.pred_dim
    
    # Override LABEL_LEN if explicitly provided via command line
    if args.label_len is not None:
        LABEL_LEN = args.label_len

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
                metadata_long, cgm_long, action_long, pred_long = build_long_trajectory_from_record(
                    rec, 
                    future_window_minutes=args.future_window_minutes,
                    image_encoder=image_encoder,
                    temp_dir=temp_dir,
                    encoding_stats=encoding_stats if image_encoder is not None else None,
                    pred_dim=PRED_DIM,  # Use the (possibly overridden) PRED_DIM value
                    label_len=LABEL_LEN,  # Use the (possibly overridden) LABEL_LEN value
                )
                td_eps = chunk_long_trajectory_with_metadata_cgm(
                    metadata_long=metadata_long,
                    cgm_long=cgm_long,
                    action_long=action_long,
                    pred_long=pred_long,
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
        f"metadata: {tuple(dataset['metadata'].shape)} "
        f"cgm: {tuple(dataset['cgm'].shape)} "
        f"action: {tuple(dataset['action'].shape)} "
        f"pred: {tuple(dataset['pred'].shape)}"
    )
    if not _HAS_TENSORDICT:
        print("NOTE: tensordict is not installed; saved a dict-of-tensors fallback. Training requires TensorDict.")


if __name__ == "__main__":
    main()


