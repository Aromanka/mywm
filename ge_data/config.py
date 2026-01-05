"""
Configuration file for FWM (Food World Model) dataset generation and training.

This module contains fixed dimensions and padding values used for state/action vectors
in the dataset generation pipeline. These values must be constant across all JSONL records
to enable batching.
"""

# ========== Fixed Dimensions for State/Action Vectors ==========
# These must be constant across all JSONL records to enable batching.

# METADATA_DIM: Dimension of metadata vector at each timestep
# Extracted from JSONL record's "metadata" field via extract_metadata function.
# Currently returns zero tensor (placeholder).
METADATA_DIM = 64  # Placeholder dimension, can be adjusted later

# CGM_DIM: Dimension of CGM observation at each timestep
# Currently a single scalar value (CGM reading at that timestamp).
CGM_DIM = 1

# ACTION_DIM: Dimension of meal action vector
# Corresponds to VAE latent code (256-dim) from food images + prompt.
# Each meal ("B"=breakfast, "L"=lunch, "D"=dinner) is encoded as a 256-dim VAE latent vector.
ACTION_DIM = 256  # VAE latent_dim

# PRED_DIM: Dimension of prediction target vector
# Each prediction contains future CGM values (cgm_{t+1}, cgm_{t+2}, ..., cgm_{t+pred_dim}).
# Default: 5 (predict next 5 CGM values)
PRED_DIM = 5  # Default prediction horizon

# ========== Padding Values ==========
# Values used to replace NaN/Inf and for padding missing data
METADATA_PAD_VALUE = 0.0  # Padding value for metadata (missing metadata values)
CGM_PAD_VALUE = -1.0  # Padding value for CGM (missing CGM values)
ACTION_PAD_VALUE = 0.0  # Padding value for actions (missing/invalid nutrition values)
PRED_PAD_VALUE = -1.0  # Padding value for predictions (missing/invalid CGM predictions)

