import os
import torch
from torch import Tensor
from typing import List, Optional, Union
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset


class HiddenStatesDataset(Dataset):
    """
    Dataset for loading hidden states from .pt file.
    
    Args:
        hidden_states_path: Path to the .pt file containing hidden states
        indices: Optional list of indices to use (for train/val/test split)
    """
    
    def __init__(self, hidden_states_path: str, indices: Optional[List[int]] = None):
        super().__init__()
        
        if not os.path.exists(hidden_states_path):
            raise FileNotFoundError(f"Hidden states file not found: {hidden_states_path}")
        
        # Load data from .pt file
        data = torch.load(hidden_states_path, map_location='cpu')
        
        if 'hidden_states' not in data:
            raise ValueError("Data file must contain 'hidden_states' key")
        
        hidden_states = data['hidden_states']
        
        # Process hidden states: ensure they are 1D tensors of shape [4096]
        self.hidden_states = []
        for hs in hidden_states:
            # Squeeze to remove any extra dimensions
            hs = hs.squeeze()
            # Ensure it's 1D
            if hs.dim() > 1:
                hs = hs.flatten()
            # Ensure it's the right shape
            if hs.shape[0] != 4096:
                raise ValueError(f"Expected hidden state dimension 4096, got {hs.shape[0]}")
            # Convert to float32 to match model dtype
            if hs.dtype != torch.float32:
                hs = hs.float()
            self.hidden_states.append(hs)
        
        # Use specified indices or all indices
        if indices is not None:
            self.indices = indices
        else:
            self.indices = list(range(len(self.hidden_states)))
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        actual_idx = self.indices[idx]
        hidden_state = self.hidden_states[actual_idx]
        # Ensure hidden state is float32 to match model dtype
        if hidden_state.dtype != torch.float32:
            hidden_state = hidden_state.float()
        # Return (hidden_state, dummy_label) to be compatible with existing training code
        return hidden_state, 0.0


class VAEDataset(LightningDataModule):
    """
    PyTorch Lightning data module for hidden states

    Args:
        hidden_states_path: Path to the .pt file containing hidden states
        train_batch_size: the batch size to use during training
        val_batch_size: the batch size to use during validation
        train_split: proportion of data to use for training (default: 0.8)
        val_split: proportion of data to use for validation (default: 0.1)
        num_workers: the number of parallel workers to create to load data
            items (see PyTorch's Dataloader documentation for more details)
        pin_memory: whether prepared items should be loaded into pinned memory
            or not. This can improve performance on GPUs
    """

    def __init__(
        self,
        hidden_states_path: str,
        train_batch_size: int = 32,
        val_batch_size: int = 32,
        train_split: float = 0.8,
        val_split: float = 0.1,
        num_workers: int = 4,
        pin_memory: bool = False,
        **kwargs,
    ):
        super().__init__()

        self.hidden_states_path = hidden_states_path
        self.train_batch_size = train_batch_size
        self.val_batch_size = val_batch_size
        self.train_split = train_split
        self.val_split = val_split
        self.num_workers = num_workers
        self.pin_memory = pin_memory

    def setup(self, stage: Optional[str] = None) -> None:
        # Load the full dataset to determine size
        temp_dataset = HiddenStatesDataset(self.hidden_states_path)
        total_size = len(temp_dataset)
        
        # Calculate split indices
        train_size = int(total_size * self.train_split)
        val_size = int(total_size * self.val_split)
        test_size = total_size - train_size - val_size
        
        # Create index lists for each split
        all_indices = list(range(total_size))
        train_indices = all_indices[:train_size]
        val_indices = all_indices[train_size:train_size + val_size]
        test_indices = all_indices[train_size + val_size:]
        
        # Create datasets with appropriate indices
        self.train_dataset = HiddenStatesDataset(self.hidden_states_path, indices=train_indices)
        self.val_dataset = HiddenStatesDataset(self.hidden_states_path, indices=val_indices)
        self.test_dataset = HiddenStatesDataset(self.hidden_states_path, indices=test_indices)
        
        print(f"Dataset splits - Train: {len(train_indices)}, Val: {len(val_indices)}, Test: {len(test_indices)}")
        
    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.train_batch_size,
            num_workers=self.num_workers,
            shuffle=True,
            pin_memory=self.pin_memory,
        )

    def val_dataloader(self) -> Union[DataLoader, List[DataLoader]]:
        return DataLoader(
            self.val_dataset,
            batch_size=self.val_batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=self.pin_memory,
        )
    
    def test_dataloader(self) -> Union[DataLoader, List[DataLoader]]:
        return DataLoader(
            self.test_dataset,
            batch_size=self.val_batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=self.pin_memory,
        )
     