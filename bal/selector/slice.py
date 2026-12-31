from abc import ABC
from collections import namedtuple

import numpy as np

from bal.utils.utils import multiprocess_agent
from .base_active_selector import BaseActiveSelector

mi_pack = None


def _init_mi_pack(pack):
    global mi_pack
    mi_pack = pack


def _mi_row_worker(idx):
    b1 = mi_pack.buf_bins[idx]
    h1 = float(mi_pack.buf_ent[idx])
    n_ref = mi_pack.ref_bins.shape[0]
    row = np.empty(n_ref, dtype=np.float32)
    for j in range(n_ref):
        row[j] = BaseActiveSelector.mutual_info_from_bins(b1, mi_pack.ref_bins[j], h1, float(mi_pack.ref_ent[j]))
    return row


class RandomSelector(BaseActiveSelector, ABC):
    def __init__(self, file_root: str, buffer_slices: list, n_outputs: int, train_paths: list, bank_paths: list):
        super().__init__(file_root, train_paths, bank_paths, n_outputs)
        self.buffer_slices = buffer_slices

    @staticmethod
    def core_iter(entity_id):
        pass

    def apply(self):
        self.indices = np.random.choice(self.buffer_slices, self.n_outputs, replace=False)

    def run(self):
        self.apply()
        return self.indices


class UncertaintySelector(BaseActiveSelector, ABC):
    def __init__(self, file_root: str, buffer_slices: list, n_outputs: int, train_paths: list, bank_paths: list):
        super().__init__(file_root, train_paths, bank_paths, n_outputs)
        self.buffer_slices = buffer_slices

    @staticmethod
    def core_iter(entity_id):
        pass

    def apply(self):
        self.indices = list(range(min(self.n_outputs, len(self.buffer_slices))))

    def run(self):
        self.apply()
        return self.indices


def _locate_buffer_indices(bank_paths, buffer_slices):
    index_map = {path: idx for idx, path in enumerate(bank_paths)}
    missing = [p for p in buffer_slices if p not in index_map]
    if missing:
        raise ValueError(f"{len(missing)} buffer slice(s) not found in unlabeled pool.")
    return [index_map[p] for p in buffer_slices]


class DensitySelector(BaseActiveSelector, ABC):
    """Greedy cosine-coverage slice selector without repeated pool spawning."""

    def __init__(
        self,
        file_root: str,
        buffer_slices: list,
        n_outputs: int,
        train_paths: list,
        bank_paths: list,
        clip=False,
        img_vmin=0,
        img_vmax=1000,
    ):
        super().__init__(file_root, train_paths, bank_paths, n_outputs, clip, img_vmin, img_vmax)
        self.buffer_slices = buffer_slices

    @staticmethod
    def core_iter(entity_id):
        pass

    def apply(self):
        img_indices = _locate_buffer_indices(self.bank_paths, self.buffer_slices)
        bank_norm = self.l2_normalize_rows(self.bank_data)
        simi_mat = bank_norm[img_indices] @ bank_norm.T
        np.maximum(simi_mat, 0.0, out=simi_mat)

        # Maintain running coverage max for O(K * N) greedy updates.
        cur_max = np.zeros(simi_mat.shape[1], dtype=np.float32)
        selected = []
        selected_mask = np.zeros(len(self.buffer_slices), dtype=bool)

        for _ in range(min(self.n_outputs, len(self.buffer_slices))):
            scores = np.maximum(cur_max, simi_mat).sum(axis=1)
            scores[selected_mask] = -np.inf
            best = int(np.argmax(scores))
            selected.append(best)
            selected_mask[best] = True
            np.maximum(cur_max, simi_mat[best], out=cur_max)

        self.indices = selected

    def run(self):
        self.read_vector()
        self.apply()
        return self.indices


class DiversitySelector(BaseActiveSelector, ABC):
    """Select slices maximizing uncertainty minus normalized MI to training slices."""

    def __init__(
        self,
        file_root: str,
        buffer_slices: list,
        n_outputs: int,
        train_paths: list,
        bank_paths: list,
        clip=False,
        img_vmin=0,
        img_vmax=1000,
        uncertainty=None,
    ):
        super().__init__(file_root, train_paths, bank_paths, n_outputs, clip, img_vmin, img_vmax)
        self.buffer_slices = buffer_slices
        self.uncertainty = uncertainty

    @staticmethod
    def core_iter(idx):
        return _mi_row_worker(idx)

    def apply(self):
        img_indices = _locate_buffer_indices(self.bank_paths, self.buffer_slices)
        buf_bins, buf_ent = self.quantize_for_mi(self.bank_data[img_indices])
        train_bins, train_ent = self.quantize_for_mi(self.train_data)
        pack = namedtuple("MIPack", ["buf_bins", "buf_ent", "ref_bins", "ref_ent"])(
            buf_bins, buf_ent, train_bins, train_ent
        )

        mi_rows = multiprocess_agent(
            _mi_row_worker,
            [(i,) for i in range(buf_bins.shape[0])],
            n_workers=self.n_workers,
            initializer=_init_mi_pack,
            initargs=(pack,),
            msg="Compute MI matrix",
        )
        mi_vec = np.mean(np.vstack(mi_rows), axis=1)
        norm_mi = self.min_max(mi_vec)
        norm_uncert = self.min_max(self.uncertainty)
        if len(norm_mi) != len(norm_uncert):
            raise ValueError("MI vector and uncertainty vector lengths do not match.")

        scores = norm_uncert - norm_mi
        k = min(self.n_outputs, len(scores))
        self.indices = np.argpartition(-scores, k - 1)[:k]

    def run(self):
        self.read_vector()
        self.apply()
        return self.indices


class HybridSelector(BaseActiveSelector, ABC):
    """Greedy hybrid slice selector maximizing coverage minus weighted MI redundancy."""

    def __init__(
        self,
        file_root: str,
        buffer_slices: list,
        n_outputs: int,
        train_paths: list,
        bank_paths: list,
        coef: float = 0.5,
        clip=False,
        img_vmin=0,
        img_vmax=1000,
    ):
        super().__init__(file_root, train_paths, bank_paths, n_outputs, clip, img_vmin, img_vmax)
        self.buffer_slices = buffer_slices
        self.coef = coef

    @staticmethod
    def core_iter(entity_id):
        pass

    def apply(self):
        img_indices = _locate_buffer_indices(self.bank_paths, self.buffer_slices)
        buf_bins, buf_ent = self.quantize_for_mi(self.bank_data[img_indices])
        train_bins, train_ent = self.quantize_for_mi(self.train_data)
        pack = namedtuple("MIPack", ["buf_bins", "buf_ent", "ref_bins", "ref_ent"])(
            buf_bins, buf_ent, train_bins, train_ent
        )

        mi_rows = multiprocess_agent(
            _mi_row_worker,
            [(i,) for i in range(buf_bins.shape[0])],
            n_workers=self.n_workers,
            initializer=_init_mi_pack,
            initargs=(pack,),
            msg="Compute MI matrix",
        )
        mi_mat = np.vstack(mi_rows)

        bank_norm = self.l2_normalize_rows(self.bank_data)
        simi_mat = bank_norm[img_indices] @ bank_norm.T
        np.maximum(simi_mat, 0.0, out=simi_mat)

        # Maintain running maxima to perform greedy selection in vectorized NumPy.
        cur_simi_max = np.zeros(simi_mat.shape[1], dtype=np.float32)
        cur_mi_max = np.zeros(mi_mat.shape[1], dtype=np.float32)
        selected = []
        selected_mask = np.zeros(len(self.buffer_slices), dtype=bool)

        for _ in range(min(self.n_outputs, len(self.buffer_slices))):
            simi_score = np.maximum(cur_simi_max, simi_mat).sum(axis=1)
            mi_score = np.maximum(cur_mi_max, mi_mat).sum(axis=1)
            score = self.min_max(simi_score) - self.coef * self.min_max(mi_score)
            score[selected_mask] = -np.inf
            best = int(np.argmax(score))
            selected.append(best)
            selected_mask[best] = True
            np.maximum(cur_simi_max, simi_mat[best], out=cur_simi_max)
            np.maximum(cur_mi_max, mi_mat[best], out=cur_mi_max)

        self.indices = selected

    def run(self):
        self.read_vector()
        self.apply()
        return self.indices
