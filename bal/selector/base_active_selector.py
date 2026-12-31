import multiprocessing as mp
import os
from abc import ABCMeta, abstractmethod
from collections import namedtuple

import numpy as np

from bal.data.io.image_file_handler import ImageFileHandler
from bal.utils.image_processor import ImageProcess
from bal.utils.utils import multiprocess_agent

shared_pack = None


class BaseActiveSelector(metaclass=ABCMeta):
    """Base class for uncertainty, density, diversity, and hybrid selectors."""

    def __init__(
        self,
        file_root: str,
        train_paths: list,
        bank_paths: list,
        n_outputs: int,
        clip: bool = False,
        img_vmin: int = 0,
        img_vmax: int = 1000,
    ):
        self.file_root = file_root
        self.train_paths = train_paths
        self.bank_paths = bank_paths
        self.train_data = None
        self.bank_data = None
        self.n_outputs = n_outputs
        self.clip = clip
        self.indices = []
        self.img_vmin = img_vmin
        self.img_vmax = img_vmax
        self.n_workers = max(1, mp.cpu_count() - 1)

    @staticmethod
    def min_max(x):
        arr = np.asarray(x, dtype=np.float64)
        min_x = arr.min()
        span = arr.max() - min_x
        return (arr - min_x) / span if span != 0 else np.zeros_like(arr)

    @staticmethod
    def l2_normalize_rows(mat):
        """Convert rows to float32 and L2-normalize for fast BLAS cosine similarity."""
        arr = np.asarray(mat, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return arr / norms

    @staticmethod
    def quantize_for_mi(data, n_bins=20):
        """Quantize each flattened row into uint8 bins and precompute marginal entropies."""
        n_rows, n_pixels = data.shape
        bins = np.empty((n_rows, n_pixels), dtype=np.uint8)
        entropies = np.empty(n_rows, dtype=np.float64)
        inv_n = 1.0 / float(n_pixels)

        for i in range(n_rows):
            row = np.asarray(data[i], dtype=np.float32)
            rmin = float(row.min())
            rmax = float(row.max())
            if rmax <= rmin:
                bins[i] = 0
                entropies[i] = 0.0
                continue
            scale = n_bins / (rmax - rmin)
            q = np.clip(((row - rmin) * scale).astype(np.int32), 0, n_bins - 1).astype(np.uint8)
            bins[i] = q
            counts = np.bincount(q, minlength=n_bins)
            p = counts[counts > 0] * inv_n
            entropies[i] = -float(np.sum(p * np.log(p)))

        return bins, entropies

    @staticmethod
    def mutual_info_from_bins(b1, b2, h1, h2, n_bins=20):
        """Compute mutual information I(X;Y) = H(X) + H(Y) - H(X,Y) using bincount."""
        joint = b1.astype(np.int32) * n_bins + b2
        counts = np.bincount(joint, minlength=n_bins * n_bins)
        pxy = counts[counts > 0] / float(b1.size)
        h_xy = -float(np.sum(pxy * np.log(pxy)))
        return max(0.0, h1 + h2 - h_xy)

    @staticmethod
    def mutual_info(img1, img2, n_bins=20):
        """Compute histogram-based mutual information between two arrays."""
        x = np.asarray(img1, dtype=np.float32).ravel()
        y = np.asarray(img2, dtype=np.float32).ravel()
        b, h = BaseActiveSelector.quantize_for_mi(np.vstack([x, y]), n_bins=n_bins)
        return BaseActiveSelector.mutual_info_from_bins(b[0], b[1], h[0], h[1], n_bins=n_bins)

    @staticmethod
    def init_pool(data_pack):
        global shared_pack
        shared_pack = data_pack

    @staticmethod
    def vec_reader(idx):
        img = np.squeeze(
            ImageFileHandler.load_image(os.path.join(shared_pack.file_root, shared_pack.paths[idx]))[0]
        ).astype(np.float16)
        if shared_pack.clip:
            img = ImageProcess.clip_and_norm(img, shared_pack.img_vmin, shared_pack.img_vmax)
        return img.flatten()

    def read_vector(self):
        data_pack_cls = namedtuple("DataPack", ["file_root", "paths", "clip", "img_vmin", "img_vmax"])
        if self.train_paths:
            train_pack = data_pack_cls(self.file_root, self.train_paths, self.clip, self.img_vmin, self.img_vmax)
            out = multiprocess_agent(
                self.vec_reader,
                [(i,) for i in range(len(self.train_paths))],
                n_workers=self.n_workers,
                initializer=self.init_pool,
                initargs=(train_pack,),
                msg="Load training data",
            )
            self.train_data = np.vstack(out)

        if self.bank_paths:
            bank_pack = data_pack_cls(self.file_root, self.bank_paths, self.clip, self.img_vmin, self.img_vmax)
            out = multiprocess_agent(
                self.vec_reader,
                [(i,) for i in range(len(self.bank_paths))],
                n_workers=self.n_workers,
                initializer=self.init_pool,
                initargs=(bank_pack,),
                msg="Load unlabeled data",
            )
            self.bank_data = np.vstack(out)

    @staticmethod
    @abstractmethod
    def core_iter(entity_id):
        pass

    @abstractmethod
    def apply(self):
        raise NotImplementedError()

    @abstractmethod
    def run(self):
        raise NotImplementedError()
