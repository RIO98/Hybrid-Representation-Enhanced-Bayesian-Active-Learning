from __future__ import annotations

from collections import OrderedDict
from inspect import signature
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from numpy import ndarray

from bal.data.io.image_file_handler import ImageFileHandler
from bal.dataloader.base_dataset import BaseDataset

_default_dtypes = OrderedDict(
    {
        "image": np.float32,
        "label": np.int32,
        "mask": np.uint8,
    }
)

_default_filenames = OrderedDict(
    {
        "image": "{root}/{slice}",
        "label": "{root}/{slice}",
        "mask": "{root}/{slice}",
    }
)


def _inspect_n_args(func) -> int:
    return len(signature(func).parameters)


class SliceImageDataset(BaseDataset):
    """2D medical slice dataset with cached transform arity checks."""

    def __init__(
        self,
        root: str,
        exts: Dict[str, str],
        patients: List[str],
        classes: Optional[List[str]] = None,
        dtypes: Dict[str, np.dtype] = _default_dtypes,
        filenames: Dict[str, str] = _default_filenames,
        normalizer: Optional[Any] = None,
        augmentor: Optional[Any] = None,
    ):
        super().__init__(root, exts, patients, classes, dtypes, filenames, normalizer, augmentor)
        if not isinstance(patients, (list, np.ndarray)):
            raise TypeError("patients must be a list or numpy ndarray.")

        self._args = locals()
        self._args.pop("self")
        self.root = root
        self.patients = patients.tolist() if isinstance(patients, np.ndarray) else patients
        self.exts = exts
        self.dtypes = dtypes
        self.augmentor = augmentor
        self.normalizer = normalizer

        # Cache transform parameter counts once instead of calling inspect.signature per sample.
        self._norm_n_args = _inspect_n_args(normalizer) if normalizer is not None else 0
        self._aug_n_args = _inspect_n_args(augmentor) if augmentor is not None else 0

    @staticmethod
    def check_input(image: np.ndarray, label: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if image.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D image, got ndim={image.ndim}")
        if image.ndim == 2:
            image = image[:, :, np.newaxis]

        if label.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D label, got ndim={label.ndim}")
        if label.ndim == 3:
            if label.shape[-1] in (1, 3):
                label = label[:, :, 0]
            else:
                raise ValueError(f"Unsupported label channel count: {label.shape[-1]}")

        return image, label

    def normalize(self, x: np.ndarray, y: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if x.ndim == 2:
            x = x[np.newaxis]
        elif x.ndim == 3:
            x = np.transpose(x, (2, 0, 1))

        if y is not None:
            if y.dtype in (np.int32, np.int64):
                if y.ndim == 3 and y.shape[-1] in (1, 3):
                    y = y[:, :, 0]
            elif y.dtype in (np.float32, np.float64):
                if y.ndim == 2:
                    y = y[np.newaxis]
                elif y.ndim == 3:
                    y = np.transpose(y, (2, 0, 1))
            else:
                raise NotImplementedError(f"Unsupported label dtype: {y.dtype}")

        if self.normalizer is not None:
            if self._norm_n_args == 2:
                x, y = self.normalizer(x, y)
            else:
                x = self.normalizer(x)
        return x, y

    def denormalize(self, x: np.ndarray, y: Optional[np.ndarray] = None) -> None:
        raise NotImplementedError()

    def load_images(self, i: int) -> tuple[dict[Any, ndarray], dict[Any, Any]]:
        images, spacings = {}, {}
        for key in self.files.keys():
            img, spacing = ImageFileHandler.load_image(self.files[key][i])
            images[key] = img.astype(self.dtypes[key])
            spacings[key] = spacing
        return images, spacings

    def get_example(self, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        images, _ = self.load_images(i)
        image, label = self.check_input(images["image"], images["label"])
        image, label = self.normalize(image, label)

        if self.augmentor is not None:
            if self._aug_n_args == 2:
                image, label = self.augmentor(image, label)
            else:
                image = self.augmentor(image)

        image_t = torch.from_numpy(np.ascontiguousarray(image))
        label_t = torch.from_numpy(np.ascontiguousarray(label))
        return image_t, label_t

    def __copy__(self):
        return SliceImageDataset(
            self._root,
            self._ext,
            self._patients,
            self._classes,
            self._dtypes,
            self._filenames,
            self._normalizer,
            self._augmentor,
        )
