import os
import glob
import random

import h5py
import cv2
import numpy as np
import torch

from src.datahandler.denoise_dataset import DenoiseDataSet
from . import regist_dataset
from ..util.util import rot_hflip_img


def _preprocess_sonar(img: np.ndarray) -> np.ndarray:
    """
    Replicates the diffusion model's preprocessing pipeline.
    Input:  float array (H, W), raw sonar amplitude
    Output: float array (H, W) in [0, 255]
    """
    img = np.abs(img).astype(np.float64)
    p99 = np.percentile(img, 99)
    img = np.clip(img, 0, p99)
    img = img / (img.max() + 1e-8)
    img = np.log1p(img)
    mean, std = img.mean(), img.std()
    img = (img - mean) / (std + 1e-8)
    img = np.clip(img, -3, 3) / 3           # → [-1, 1]
    img = (img + 1) / 2 * 255               # → [0, 255]
    return img.astype(np.float32)


def _add_gamma_speckle(img: np.ndarray, n_looks: int = 1) -> np.ndarray:
    """
    Multiplicative Gamma speckle: y = x * n, n ~ Gamma(L, 1/L).
    E[n] = 1, so the mean is preserved.
    Input/output: float array in [0, 255].
    """
    speckle = np.random.gamma(shape=n_looks, scale=1.0 / n_looks, size=img.shape)
    noisy = img * speckle
    return np.clip(noisy, 0, 255).astype(np.float32)


def _to_tensor(arr: np.ndarray) -> torch.Tensor:
    """(H, W) float32 → (1, H, W) float32 tensor."""
    return torch.from_numpy(np.ascontiguousarray(arr[np.newaxis, :, :]))


@regist_dataset
class SonarReal(DenoiseDataSet):
    """
    Self-supervised dataset from real sonar .h5 files.
    Each file contains key 'images' with shape (N, 3, 128, 128).
    Channels are collapsed to 1-ch grayscale, then the diffusion
    preprocessing pipeline is applied.
    Returns: {'real_noisy': Tensor(1, 128, 128)}
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _scan(self):
        dataset_path = os.path.join(self.dataset_dir, 'sonar', 'real')
        assert os.path.exists(dataset_path), \
            'Sonar real dataset not found: %s' % dataset_path

        for h5_path in sorted(glob.glob(os.path.join(dataset_path, '*.h5'))):
            with h5py.File(h5_path, 'r') as f:
                n = f['images'].shape[0]
            for idx in range(n):
                self.img_paths.append((h5_path, idx))

    def _load_data(self, data_idx):
        h5_path, idx = self.img_paths[data_idx]
        with h5py.File(h5_path, 'r') as f:
            raw = f['images'][idx].astype(np.float32)  # (3, 128, 128)

        gray = raw.mean(axis=0)                         # (128, 128)
        processed = _preprocess_sonar(gray)             # [0, 255]
        return {'real_noisy': _to_tensor(processed)}


@regist_dataset
class SonarSynthetic(DenoiseDataSet):
    """
    Supervised dataset using clean PNG outputs from the diffusion model.
    Gamma speckle noise is synthesised to create paired (noisy, clean) data.
    Returns: {'clean': Tensor(1, H, W), 'syn_noisy': Tensor(1, H, W)}
    """

    def __init__(self, n_looks: int = 1, *args, **kwargs):
        self.n_looks = n_looks
        super().__init__(*args, **kwargs)

    def _scan(self):
        dataset_path = os.path.join(self.dataset_dir, 'sonar', 'synthetic')
        assert os.path.exists(dataset_path), \
            'Sonar synthetic dataset not found: %s' % dataset_path

        self.img_paths = sorted(glob.glob(os.path.join(dataset_path, '*.png')))
        assert len(self.img_paths) > 0, \
            'No PNG files found in %s' % dataset_path

    def _load_data(self, data_idx):
        png_path = self.img_paths[data_idx]

        img = cv2.imread(png_path, cv2.IMREAD_GRAYSCALE)
        assert img is not None, 'Failed to load image: %s' % png_path

        clean = img.astype(np.float32)                  # [0, 255]
        noisy = _add_gamma_speckle(clean, self.n_looks)

        return {
            'clean':     _to_tensor(clean),
            'syn_noisy': _to_tensor(noisy),
        }


@regist_dataset
class SonarKLSG(DenoiseDataSet):
    """
    Test-only dataset for KLSG sonar images (no ground truth).
    Accepts either .h5 files (key 'images') or .png/.jpg files.
    Returns: {'real_noisy': Tensor(1, H, W)}
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _scan(self):
        dataset_path = os.path.join(self.dataset_dir, 'sonar', 'klsg')
        assert os.path.exists(dataset_path), \
            'KLSG dataset not found: %s' % dataset_path

        h5_files = sorted(glob.glob(os.path.join(dataset_path, '*.h5')))
        if h5_files:
            for h5_path in h5_files:
                with h5py.File(h5_path, 'r') as f:
                    n = f['images'].shape[0]
                for idx in range(n):
                    self.img_paths.append(('h5', h5_path, idx))
        else:
            for ext in ('*.png', '*.jpg', '*.PNG', '*.JPG'):
                for p in sorted(glob.glob(os.path.join(dataset_path, ext))):
                    self.img_paths.append(('img', p, None))

    def _load_data(self, data_idx):
        entry = self.img_paths[data_idx]

        if entry[0] == 'h5':
            _, h5_path, idx = entry
            with h5py.File(h5_path, 'r') as f:
                raw = f['images'][idx].astype(np.float32)  # (3, H, W)
            gray = raw.mean(axis=0)
            processed = _preprocess_sonar(gray)
        else:
            _, img_path, _ = entry
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            assert img is not None, 'Failed to load image: %s' % img_path
            processed = _preprocess_sonar(img.astype(np.float32))

        return {'real_noisy': _to_tensor(processed)}


@regist_dataset
class SonarMixed(DenoiseDataSet):
    """
    Combined real + synthetic dataset for SS-BSN sonar training.

    Concatenates real noisy patches (from SASSED h5 files) and synthetic clean
    patches (from diffusion-model PNGs, with Gamma speckle added on-the-fly).
    All samples expose the same five keys so PyTorch's default collate_fn can
    batch them without a custom collate function:

      noisy      (1, H, W) – image fed to the network
      real_noisy (1, H, W) – real patch; zero tensor for synthetic samples
      syn_noisy  (1, H, W) – gamma-speckled clean; zero tensor for real samples
      clean      (1, H, W) – diffusion-model output; zero tensor for real samples
      has_clean  bool[]    – True for synthetic samples, False for real samples

    Loss functions use ``has_clean`` to compute the supervised term only on the
    subset of samples where clean ground truth is available.
    """

    def __init__(self, n_looks: int = 1, **kwargs):
        self.n_looks = n_looks
        super().__init__(**kwargs)

    def _scan(self):
        dataset_path = os.path.join(self.dataset_dir, 'sonar')

        # ── preload real h5 patches into RAM ──────────────────────────────
        # (129 images × 128×128 float32 ≈ 25 MB — negligible)
        real_dir = os.path.join(dataset_path, 'real')
        assert os.path.exists(real_dir), \
            'Sonar real dataset not found: %s' % real_dir
        self._real_cache = []   # list of preprocessed (1, 128, 128) float32 tensors
        for h5_path in sorted(glob.glob(os.path.join(real_dir, '*.h5'))):
            with h5py.File(h5_path, 'r') as f:
                images = f['images'][:]             # (N, 3, 128, 128) float32
            for raw in images:
                gray = raw.mean(axis=0)             # (128, 128)
                self._real_cache.append(_to_tensor(_preprocess_sonar(gray)))
        assert self._real_cache, 'No .h5 files found in %s' % real_dir
        n_real = len(self._real_cache)

        # ── preload synthetic PNGs into RAM ───────────────────────────────
        # (5000 × 128×128 uint8 ≈ 82 MB raw; ~328 MB as float32)
        syn_dir = os.path.join(dataset_path, 'synthetic')
        assert os.path.exists(syn_dir), \
            'Sonar synthetic dataset not found: %s' % syn_dir
        self._syn_cache = []    # list of (128, 128) float32 arrays [0, 255]
        for p in sorted(glob.glob(os.path.join(syn_dir, '*.png'))):
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            assert img is not None, 'Failed to load: %s' % p
            self._syn_cache.append(img.astype(np.float32))
        assert self._syn_cache, 'No PNG files found in %s' % syn_dir
        n_syn = len(self._syn_cache)

        # img_paths: index into caches
        # ('real', cache_idx) or ('syn', cache_idx)
        self.img_paths = (
            [('real', i) for i in range(n_real)] +
            [('syn',  i) for i in range(n_syn)]
        )

    def _load_data(self, data_idx):
        kind, cache_idx = self.img_paths[data_idx]
        ZERO = torch.zeros(1, 128, 128)

        if kind == 'real':
            img = self._real_cache[cache_idx]   # already preprocessed tensor
            return {
                'real_noisy': img,
                'syn_noisy':  ZERO,
                'clean':      ZERO,
                'has_clean':  torch.tensor(False),
            }
        else:
            clean_np = self._syn_cache[cache_idx]          # (128,128) float32
            noisy_np = _add_gamma_speckle(clean_np, self.n_looks)
            return {
                'real_noisy': ZERO,
                'syn_noisy':  _to_tensor(noisy_np),
                'clean':      _to_tensor(clean_np),
                'has_clean':  torch.tensor(True),
            }

    def __getitem__(self, idx):
        """Override base __getitem__ to set ``noisy`` correctly for both types."""
        data_idx = idx % self.n_data
        data = self._load_data(data_idx)

        # Consistent augmentation across all image tensors
        if self.aug is not None:
            rot   = random.randint(0, 3)
            hflip = random.randint(0, 1)
            if rot != 0 or hflip != 0:
                for key in ('real_noisy', 'syn_noisy', 'clean'):
                    data[key] = rot_hflip_img(data[key], rot, hflip)

        # noisy = real image for real samples, speckled image for synthetic
        data['noisy'] = data['syn_noisy'] if data['has_clean'].item() else data['real_noisy']

        return data
