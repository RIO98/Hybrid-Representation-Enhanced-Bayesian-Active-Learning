from abc import ABC
from collections import namedtuple

import numpy as np

from bal.utils.utils import multiprocess_agent
from .base_active_selector import BaseActiveSelector

dpack = None


class RandomSelector(BaseActiveSelector, ABC):
    def __init__(self, file_root: str, buffer_cases: list, n_outputs: int, train_paths: list, bank_paths: list):
        super().__init__(file_root, train_paths, bank_paths, n_outputs)
        self.buffer_cases = buffer_cases

    @staticmethod
    def core_iter(case_name):
        pass

    def apply(self):
        self.indices = np.random.choice(self.buffer_cases, self.n_outputs, replace=False)

    def run(self):
        self.apply()
        return self.indices


class UncertaintySelector(BaseActiveSelector, ABC):
    def __init__(self, file_root: str, buffer_cases: list, n_outputs: int, train_paths: list, bank_paths: list):
        super().__init__(file_root, train_paths, bank_paths, n_outputs)
        self.buffer_cases = buffer_cases

    @staticmethod
    def core_iter(case_name):
        pass

    def apply(self):
        self.indices = self.buffer_cases[: self.n_outputs]

    def run(self):
        self.apply()
        return self.indices


class DensitySelector(BaseActiveSelector, ABC):
    """Select the candidate volume with highest cosine coverage over the unlabeled pool."""

    def __init__(
        self,
        file_root: str,
        buffer_cases: list,
        n_outputs: int,
        train_paths: list,
        bank_paths: list,
        clip=False,
        img_vmin=0,
        img_vmax=1000,
    ):
        super().__init__(file_root, train_paths, bank_paths, n_outputs, clip, img_vmin, img_vmax)
        self.buffer_cases = buffer_cases

    @staticmethod
    def core_iter(case_name):
        pass

    def apply(self):
        bank_norm = self.l2_normalize_rows(self.bank_data)
        simi_scores = np.empty(len(self.buffer_cases), dtype=np.float64)

        for idx, case_name in enumerate(self.buffer_cases):
            img_indices = [i for i, pth in enumerate(self.bank_paths) if case_name in pth]
            simi_mat = bank_norm[img_indices] @ bank_norm.T
            np.maximum(simi_mat, 0.0, out=simi_mat)
            simi_scores[idx] = float(simi_mat.max(axis=0).sum())

        self.indices = [self.buffer_cases[int(np.argmax(simi_scores))]]

    def run(self):
        self.read_vector()
        self.apply()
        return self.indices


class DiversitySelector(BaseActiveSelector, ABC):
    """Select the candidate volume balancing uncertainty and low mutual information to training data."""

    def __init__(
        self,
        file_root: str,
        buffer_cases: list,
        n_outputs: int,
        train_paths: list,
        bank_paths: list,
        clip=False,
        img_vmin=0,
        img_vmax=1000,
        uncertainty=None,
    ):
        super().__init__(file_root, train_paths, bank_paths, n_outputs, clip, img_vmin, img_vmax)
        self.buffer_cases = buffer_cases
        self.uncertainty = uncertainty

    @staticmethod
    def init_dpack(data_pack):
        global dpack
        dpack = data_pack

    @staticmethod
    def core_iter(idx):
        b1 = dpack.buf_bins[idx]
        h1 = float(dpack.buf_ent[idx])
        n_train = dpack.train_bins.shape[0]
        mi_vec = np.empty(n_train, dtype=np.float32)
        for j in range(n_train):
            mi_vec[j] = BaseActiveSelector.mutual_info_from_bins(b1, dpack.train_bins[j], h1, float(dpack.train_ent[j]))
        return mi_vec

    def apply(self):
        train_bins, train_ent = self.quantize_for_mi(self.train_data)
        pack_cls = namedtuple("MIPack", ["buf_bins", "buf_ent", "train_bins", "train_ent"])
        mi_scores = np.empty(len(self.buffer_cases), dtype=np.float64)

        for idx, case_name in enumerate(self.buffer_cases):
            img_indices = [i for i, pth in enumerate(self.bank_paths) if case_name in pth]
            buf_bins, buf_ent = self.quantize_for_mi(self.bank_data[img_indices])
            pack = pack_cls(buf_bins, buf_ent, train_bins, train_ent)
            mi_vectors = multiprocess_agent(
                self.core_iter,
                [(i,) for i in range(buf_bins.shape[0])],
                n_workers=self.n_workers,
                initializer=self.init_dpack,
                initargs=(pack,),
                msg="Compute MI scores",
            )
            mi_scores[idx] = float(np.mean(np.vstack(mi_vectors)))

        score = self.min_max(self.uncertainty) - self.min_max(mi_scores)
        self.indices = [self.buffer_cases[int(np.argmax(score))]]

    def run(self):
        self.read_vector()
        self.apply()
        return self.indices


class HybridSelector(BaseActiveSelector, ABC):
    """Select the candidate volume maximizing density minus weighted MI redundancy."""

    def __init__(
        self,
        file_root: str,
        buffer_cases: list,
        n_outputs: int,
        train_paths: list,
        bank_paths: list,
        coef: float = 0.5,
        clip=False,
        img_vmin=0,
        img_vmax=1000,
    ):
        super().__init__(file_root, train_paths, bank_paths, n_outputs, clip, img_vmin, img_vmax)
        self.buffer_cases = buffer_cases
        self.coef = coef

    @staticmethod
    def init_dpack(data_pack):
        global dpack
        dpack = data_pack

    @staticmethod
    def core_iter(case_name):
        pass

    def apply(self):
        bank_norm = self.l2_normalize_rows(self.bank_data)
        train_bins, train_ent = self.quantize_for_mi(self.train_data)
        pack_cls = namedtuple("MIPack", ["buf_bins", "buf_ent", "train_bins", "train_ent"])

        n_cases = len(self.buffer_cases)
        mi_scores = np.empty(n_cases, dtype=np.float64)
        simi_scores = np.empty(n_cases, dtype=np.float64)

        for idx, case_name in enumerate(self.buffer_cases):
            img_indices = [i for i, pth in enumerate(self.bank_paths) if case_name in pth]
            buf_bins, buf_ent = self.quantize_for_mi(self.bank_data[img_indices])
            pack = pack_cls(buf_bins, buf_ent, train_bins, train_ent)

            mi_rows = multiprocess_agent(
                DiversitySelector.core_iter,
                [(i,) for i in range(buf_bins.shape[0])],
                n_workers=self.n_workers,
                initializer=DiversitySelector.init_dpack,
                initargs=(pack,),
                msg="Compute MI scores",
            )
            mi_scores[idx] = float(np.vstack(mi_rows).max(axis=0).sum())

            simi_mat = bank_norm[img_indices] @ bank_norm.T
            np.maximum(simi_mat, 0.0, out=simi_mat)
            simi_scores[idx] = float(simi_mat.max(axis=0).sum())

        score = self.min_max(simi_scores) - self.coef * self.min_max(mi_scores)
        self.indices = [self.buffer_cases[int(np.argmax(score))]]

    def run(self):
        self.read_vector()
        self.apply()
        return self.indices
