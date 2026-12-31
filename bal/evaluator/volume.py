import os
from abc import ABC
from glob import glob

import numpy as np
from natsort import natsorted

from .base_evaluator import BaseEvaluator
from ..selector.volume import DensitySelector, DiversitySelector, HybridSelector, RandomSelector, UncertaintySelector

ACTIVE_SELECTORS = {
    "random": RandomSelector,
    "unc": UncertaintySelector,
    "simi": DensitySelector,
    "mi": DiversitySelector,
    "simi_mi": HybridSelector,
}


class ActiveEvaluator(BaseEvaluator, ABC):
    """Volume-level evaluator computing mean supra-threshold uncertainty."""

    def get_uncertainty(self):
        uncert_paths = natsorted(glob(os.path.join(self.bank_root, self.patient, "image_*_uncert.mha")))
        uncert = self.load_test_slices(uncert_paths, data_type=np.float32)
        valid = uncert[uncert >= self.threshold]
        return float(valid.mean()) if valid.size > 0 else 0.0
