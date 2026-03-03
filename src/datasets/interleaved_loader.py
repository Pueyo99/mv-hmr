"""Interleaved DataLoader for multi-dataset training with heterogeneous batch shapes."""

from typing import Dict

from torch_geometric.loader import DataLoader


class InterleavedLoader:
    """Yields batches from multiple DataLoaders in round-robin order.

    This ensures that each batch contains samples from only one dataset,
    avoiding shape mismatches when datasets have different camera counts.

    Example:
        >>> loader = InterleavedLoader({
        ...     "chi3d": chi3d_loader,      # C=4 cameras
        ...     "harmony4d": h4d_loader,    # C=20 cameras
        ... })
        >>> for batch in loader:
        ...     P, L, C = batch["mask"].shape  # C is 4 or 20
    """

    def __init__(self, loaders: Dict[str, DataLoader]):
        self.loaders = loaders

    def prepare(self, accelerator):
        """Prepare all inner DataLoaders with the accelerator for distributed training."""
        self.loaders = {k: accelerator.prepare(v) for k, v in self.loaders.items()}
        return self

    def __iter__(self):
        iterators = {k: iter(v) for k, v in self.loaders.items()}
        active = set(iterators.keys())

        # Round-robin: yield one batch from each loader in turn
        while active:
            for name in list(active):
                try:
                    yield next(iterators[name])
                except StopIteration:
                    active.discard(name)

    def __len__(self):
        return sum(len(loader) for loader in self.loaders.values())
