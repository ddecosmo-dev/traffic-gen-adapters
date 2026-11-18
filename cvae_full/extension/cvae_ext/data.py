"""Explicit local AV2 subsets; no implicit full-data downloads or deletions."""
from pathlib import Path

import pytorch_lightning as pl
import torch
from torch_geometric.loader import DataLoader
from datasets import ArgoverseV2Dataset
from transforms import TargetBuilder


class LocalAV2Dataset(ArgoverseV2Dataset):
    def __init__(self, root, split, **kwargs):
        raw = Path(root).resolve() / split / 'raw'
        if not raw.is_dir() or not any(raw.glob('*/scenario_*.parquet')):
            raise FileNotFoundError(f'No prepared {split} scenarios at {raw}; run prepare_subset.py first.')
        super().__init__(str(Path(root).resolve()), split, **kwargs)
        self._num_samples = len(self._raw_file_names)

    @property
    def processed_file_names(self):
        return [name + '.pkl' for name in sorted(self._raw_file_names)]

    def download(self):
        raise RuntimeError('Automatic full-dataset download is disabled. Prepare an explicit local subset.')

    def _download(self):
        # Raw scenarios were explicitly checked before upstream initialization.
        return

    def _process(self):
        folder = Path(self.processed_dir)
        folder.mkdir(parents=True, exist_ok=True)
        original = self._raw_file_names
        missing = [name for name in original if not (folder / (name + '.pkl')).is_file()]
        if missing:
            self._raw_file_names = missing
            try:
                self.process()
            finally:
                self._raw_file_names = original

    def len(self):
        return len(self._raw_file_names)


def eligible_dataset(root, split):
    dataset = LocalAV2Dataset(root, split, transform=TargetBuilder(50, 60))
    # The identical subset and upstream vehicle/lane mask are used by both models.
    import torch
    indices = []
    for index in range(len(dataset)):
        sample = dataset[index]
        mask = sample['agent']['mask']
        if int(mask.sum()) >= 2:
            valid = sample['agent']['predict_mask'][mask, 50:]
            if bool(valid.all()):
                indices.append(index)
    if not indices:
        raise RuntimeError(f'No complete multi-vehicle scenes in {split}; download more scenarios.')
    print(f'{split}: {len(indices)}/{len(dataset)} scenes have >=2 complete eligible vehicle tracks')
    return torch.utils.data.Subset(dataset, indices)


class LocalAV2DataModule(pl.LightningDataModule):
    def __init__(self, root, batch_size=8, num_workers=2, seed=42):
        super().__init__()
        self.root, self.batch_size, self.num_workers = root, batch_size, num_workers
        self.seed = seed

    def setup(self, stage=None):
        self.train_dataset = eligible_dataset(self.root, 'train')
        self.val_dataset = eligible_dataset(self.root, 'val')

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True,
                          num_workers=self.num_workers, pin_memory=True,
                          generator=torch.Generator().manual_seed(self.seed),
                          persistent_workers=self.num_workers > 0)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False,
                          num_workers=self.num_workers, pin_memory=True,
                          generator=torch.Generator().manual_seed(self.seed + 1),
                          persistent_workers=self.num_workers > 0)

