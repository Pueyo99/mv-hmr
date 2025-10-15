# Evaluation Script

This script evaluates a trained model on the CHI3D dataset and saves the predicted SMPL parameters for each sequence.

## Usage

### Basic Usage

```bash
python evaluate.py eval.checkpoint=/path/to/checkpoint
```

### With Custom Output Directory

```bash
python evaluate.py eval.checkpoint=/path/to/checkpoint \
                   eval.output_dir=outputs/my_predictions
```

### Evaluate on Training Set

```bash
python evaluate.py eval.checkpoint=/path/to/checkpoint \
                   eval.split=train
```

### Full Example

```bash
python evaluate.py eval.checkpoint=outputs/baseline_refactor/checkpoints/best \
                   eval.output_dir=outputs/predictions/baseline \
                   eval.dataset_root=/mnt/gpid08/users/jorge.pueyo/chi3d/ \
                   eval.split=val \
                   eval.batch_size=1
```

## Configuration

The evaluation script uses the configuration file at `src/configs/eval.yaml`. You can override any parameter via command line:

### Available Parameters

- `eval.checkpoint` (required): Path to the checkpoint directory (e.g., `outputs/experiment/checkpoints/best`)
- `eval.output_dir`: Directory where predictions will be saved (default: `outputs/predictions`)
- `eval.dataset_root`: Root directory of the CHI3D dataset (default: `/mnt/gpid08/users/jorge.pueyo/chi3d/`)
- `eval.split`: Dataset split to evaluate - `train` or `val` (default: `val`)
- `eval.batch_size`: Batch size for evaluation (default: `1`)
- `eval.num_workers`: Number of data loading workers (default: `4`)

### Model Configuration

The model configuration should match the one used during training. You can override model parameters if needed:

```bash
python evaluate.py eval.checkpoint=/path/to/checkpoint \
                   model.temporal_layers=12 \
                   model.spatial_layers=0
```

## Output Format

For each sequence in the dataset, the script saves a `.pt` file containing the predicted SMPL parameters in camera space:

```python
{
    'body_pose': torch.Tensor,      # Shape: (P, L, C, 63) - Body pose parameters
    'betas': torch.Tensor,          # Shape: (P, L, C, 10) - Shape parameters
    'global_orient': torch.Tensor,  # Shape: (P, L, C, 3) - Global orientation
    'transl': torch.Tensor,         # Shape: (P, L, C, 3) - Translation in camera space
}
```

Where:
- `P`: Number of people in the sequence
- `L`: Sequence length (number of frames)
- `C`: Number of cameras (4 for CHI3D)

### Loading Predictions

```python
import torch

# Load predictions for a specific sequence
predictions = torch.load('outputs/predictions/s03_Hug_1.pt')

# Access individual parameters
body_pose = predictions['body_pose']      # (P, L, C, 63)
betas = predictions['betas']              # (P, L, C, 10)
global_orient = predictions['global_orient']  # (P, L, C, 3)
transl = predictions['transl']            # (P, L, C, 3)
```

## Notes

- The script uses the same preprocessing and normalization as during training
- Predictions are saved in camera space (in-cam), not world space
- The script runs in evaluation mode (no gradient computation)
- Progress is displayed with a progress bar showing the last saved sequence
- All predictions are saved on CPU to minimize memory usage

## Example Workflow

1. Train a model:
```bash
python train.py
```

2. Evaluate the best checkpoint:
```bash
python evaluate.py eval.checkpoint=outputs/baseline_refactor/checkpoints/best
```

3. Load and analyze predictions:
```python
import torch
from pathlib import Path

pred_dir = Path('outputs/predictions')
for pred_file in pred_dir.glob('*.pt'):
    predictions = torch.load(pred_file)
    print(f"{pred_file.stem}: {predictions['body_pose'].shape}")
```
