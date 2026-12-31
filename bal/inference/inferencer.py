import os
from functools import partial

import numpy as np
import torch
import tqdm

from bal.data.io.meta_image import MetaImage
from bal.models.links import MCSampler
from bal.utils.image_processor import ImageProcess


class Inferencer:
    """Batched Monte Carlo Dropout inferencer for 3D medical image volumes."""

    def __init__(
        self,
        save_dir,
        image_paths,
        model,
        snapshot,
        gpu_id=0,
        mc_iteration=10,
        clip_range=(0, 1000),
        is_skin=False,
        batch_size=16,
        use_amp=False,
    ):
        self.save_dir = save_dir
        self.image_paths = image_paths
        self.model = model
        self.snapshot = snapshot
        self.gpu_id = gpu_id
        self.mc_iteration = mc_iteration
        self.clip_range = clip_range
        self.is_skin = is_skin
        self.batch_size = max(1, int(batch_size))
        self.use_amp = bool(use_amp)

    def run(self):
        use_cuda = torch.cuda.is_available() and self.gpu_id >= 0
        device = torch.device(f"cuda:{self.gpu_id}" if use_cuda else "cpu")

        model = MCSampler(
            self.model,
            mc_iteration=self.mc_iteration,
            activation=partial(torch.softmax, dim=1),
            reduce_mean=partial(torch.argmax, dim=1),
            reduce_var=partial(torch.mean, dim=1),
        )
        model.load_state_dict(torch.load(self.snapshot, map_location=device))
        model.to(device).eval()
        print(f"Loaded checkpoint: {self.snapshot}")

        for image_path in tqdm.tqdm(self.image_paths):
            self._predict(image_path, model, device, use_cuda)

    def _predict(self, volume_file, model, device, use_cuda):
        patient = volume_file.split(os.sep)[-2]
        filename, file_ext = os.path.splitext(os.path.basename(volume_file))
        volume, header = MetaImage.read(volume_file)
        if volume.ndim != 3:
            raise ValueError(f"Expected a 3D volume, got shape {volume.shape}")

        # Normalize the entire volume once and run batched slice inference.
        norm_vol = ImageProcess.clip_and_norm(volume, *self.clip_range).astype(np.float32, copy=False)
        n_slices = norm_vol.shape[0]
        labels_list = []
        uncert_list = []

        with torch.inference_mode(), torch.cuda.amp.autocast(enabled=(self.use_amp and use_cuda)):
            for start in range(0, n_slices, self.batch_size):
                batch_np = norm_vol[start : start + self.batch_size, np.newaxis, :, :]
                batch_tensor = torch.from_numpy(batch_np).to(device, non_blocking=True)
                label, uncert = model(batch_tensor)
                labels_list.append(label.cpu().numpy())
                uncert_list.append(uncert.cpu().numpy())

        labels = np.concatenate(labels_list, axis=0).astype(np.int16, copy=False)
        uncertainty = np.concatenate(uncert_list, axis=0).astype(np.float32, copy=False)

        pred_save_dir = os.path.join(self.save_dir, patient)
        os.makedirs(pred_save_dir, exist_ok=True)
        header["CompressedData"] = True
        MetaImage.write(os.path.join(pred_save_dir, f"{filename}_pred{file_ext}"), labels, header)
        if not self.is_skin:
            MetaImage.write(os.path.join(pred_save_dir, f"{filename}_uncert{file_ext}"), uncertainty, header)
