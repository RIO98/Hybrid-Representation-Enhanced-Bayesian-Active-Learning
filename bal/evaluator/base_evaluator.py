import os
from abc import ABCMeta, abstractmethod
from glob import glob

import numpy as np
import pandas as pd
from medpy.metric import dc
from natsort import natsorted

from bal.data.io.image_file_handler import ImageFileHandler


class BaseEvaluator(metaclass=ABCMeta):
    """Base evaluator computing case-wise Dice or uncertainty metrics."""

    def __init__(
        self,
        pt: str,
        threshold: float,
        test_root: str,
        bank_root: str,
        ref_root: str,
        mode: str = "testing",
        n_classes: int = 5,
    ):
        self.patient = pt
        self.mode = mode
        self.test_root = test_root
        self.bank_root = bank_root
        self.ref_root = ref_root
        self.threshold = threshold
        self.n_classes = n_classes

    @staticmethod
    def load_test_slices(paths, data_type=np.uint8):
        lbls = []
        for path in paths:
            tmp_lbl, _ = ImageFileHandler.load_image(path)
            if tmp_lbl.shape[-1] != 1:
                raise ValueError(f"Expected singleton last dimension in {path}, got {tmp_lbl.shape}")
            lbls.append(tmp_lbl[..., 0])
        return np.asarray(lbls, dtype=data_type)

    def calculate_dc(self):
        test_paths = natsorted(glob(os.path.join(self.test_root, self.patient, "image_*_pred.mha")))
        ref_paths = natsorted(glob(os.path.join(self.ref_root, self.patient, "label_*.mha")))
        if len(test_paths) != len(ref_paths):
            raise AssertionError(f"Slice count mismatch in case {self.patient}")

        test_lbl = self.load_test_slices(test_paths)
        ref_lbl = self.load_test_slices(ref_paths)
        n_unique = len(np.unique(ref_lbl))
        if n_unique != self.n_classes:
            raise AssertionError(f"Expected {self.n_classes} classes in case {self.patient}, got {n_unique}")

        dice_coef = [dc(test_lbl == cls_idx, ref_lbl == cls_idx) for cls_idx in range(1, n_unique)]
        dice_coef.append(float(np.mean(dice_coef)))
        return dice_coef

    @abstractmethod
    def get_uncertainty(self):
        raise NotImplementedError()

    def run(self):
        index = [self.patient.replace("_label", "")]
        if self.mode == "testing":
            return pd.DataFrame(data=[self.calculate_dc()], columns=list(range(1, self.n_classes)) + ["all"], index=index)
        if self.mode == "databank":
            return pd.DataFrame(data=[self.get_uncertainty()], columns=["all"], index=index)
        raise ValueError(f"Unsupported mode: {self.mode}")
