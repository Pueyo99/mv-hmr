# Resume Training from Checkpoint

This document explains how to resume training from a previously saved checkpoint.

## Overview

The training script now supports resuming from checkpoints, which allows you to:
- Continue training after interruption
- Resume from a specific epoch
- Maintain training state (epoch number, best validation loss, early stopping counter)

## Configuration

Add the `resume_from` parameter to your training configuration:

```yaml
train:
  # ... other training config ...
  resume_from: /path/to/checkpoint/directory
```

Or pass it via command line:

```bash
python train.py train.resume_from=/path/to/checkpoint/directory
```

## Checkpoint Structure

Each checkpoint directory contains:
- Model weights (saved by Accelerator)
- Optimizer state (saved by Accelerator)
- Scheduler state (saved by Accelerator)
- `training_state.json` - Contains:
  - `epoch`: Last completed epoch
  - `best_val_loss`: Best validation loss so far
  - `steps_without_improvement`: Counter for early stopping

## Examples

### Resume from best checkpoint
```bash
python train.py train.resume_from=outputs/my_experiment/checkpoints/best
```

### Resume from specific epoch
```bash
python train.py train.resume_from=outputs/my_experiment/checkpoints/epoch_50
```

### Resume after interruption
```bash
python train.py train.resume_from=outputs/my_experiment/checkpoints/interrupted
```

## What Gets Restored

When resuming training, the following are restored:
1. **Model weights** - Exact model state from checkpoint
2. **Optimizer state** - Momentum, learning rate, etc.
3. **Scheduler state** - Learning rate schedule progress
4. **Training state** - Epoch counter, best validation loss, early stopping counter

## Notes

- Training will resume from `epoch + 1` (the epoch after the checkpoint)
- If `training_state.json` is missing, the model/optimizer will still load but epoch will start from 0
- The checkpoint path should point to the checkpoint directory (not a file)
- Make sure the model architecture in your config matches the checkpoint

## Example Workflow

```bash
# Start training
python train.py experiment.name=my_experiment

# Training gets interrupted at epoch 50
# Checkpoint saved to: outputs/my_experiment/checkpoints/interrupted

# Resume training
python train.py experiment.name=my_experiment train.resume_from=outputs/my_experiment/checkpoints/interrupted
# Training will continue from epoch 51
```
