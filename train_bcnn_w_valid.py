import argparse
import os
import time
from collections import OrderedDict
from functools import partial

import numpy as np
import torch
import tqdm
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader
from torchinfo import summary

from bal.data.augmentor import Affine2D, DataAugmentor, Distort2D, Flip2D, RandomErasing2D
from bal.data.normalizer import Clip2D, Normalizer
from bal.dataloader.slice_image_dataset import SliceImageDataset
from bal.models import BayesianUNet
from bal.models.functions.accuracy import dice_score_2d
from bal.models.functions.loss import focal_loss, softmax_cross_entropy
from bal.models.links import Classifier
from bal.utils import presets
from bal.utils.csv_logger import CSVLogger
from bal.utils.utils import fixed_seed, save_args
from bal.utils.visualizer import Visualizer
from bal.utils.weight_config import get_class_weight


def tensor2array(var):
    """Convert a PyTorch tensor to a detached NumPy array on CPU."""
    if not isinstance(var, torch.Tensor):
        raise TypeError("Expected a torch.Tensor input.")
    return var.detach().cpu().numpy()


def train_phase(predictor, train, valid, args):
    """Run iterative training, visualization, validation, and checkpointing."""
    print(f"Classes: {train.n_classes} | Train samples: {len(train)} | Valid samples: {len(valid)}")

    use_cuda = torch.cuda.is_available() and args.gpu >= 0
    device = torch.device(f"cuda:{args.gpu}" if use_cuda else "cpu")
    use_amp = bool(args.amp and use_cuda)

    persistent = args.n_workers > 0
    train_loader = DataLoader(
        train,
        args.batch_size,
        shuffle=args.shuffle,
        num_workers=args.n_workers,
        pin_memory=use_cuda,
        persistent_workers=persistent,
    )
    valid_loader = DataLoader(
        valid,
        args.batch_size,
        shuffle=False,
        num_workers=args.n_workers,
        pin_memory=use_cuda,
        persistent_workers=persistent,
    )

    class_weight = get_class_weight(args.cls_weights).to(device)
    if args.loss_func == "ce":
        loss_fun = partial(softmax_cross_entropy, normalize=False, class_weight=class_weight)
    elif args.loss_func == "focal":
        loss_fun = partial(focal_loss, weight=class_weight, reduction="sum")
    else:
        raise NotImplementedError(f"Unsupported loss function: {args.loss_func}")

    model = Classifier(predictor, lossfun=loss_fun).to(device)
    summary(model, input_size=(8, 1, 256, 256))

    weight_decay = 1e-5
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    visualizer = Visualizer()
    csv_path = os.path.join(args.model_save_dir, "logs.csv")
    logger = CSVLogger(csv_path, ["epoch", "iteration", "training/loss", "time cost"])

    case_series = args.train_patients.split(os.sep)[-5]
    step = args.train_patients.split(os.sep)[-1].replace("id-list_trial-", "").replace("_training-0.txt", "")
    exp_name = args.train_patients.split(os.sep)[-2]
    writer = SummaryWriter(f"runs/{case_series}/seed_{args.seed}/{args.n_layers}layer/{exp_name}/stage{step}")
    print(f"Experiment: {exp_name}_stage_{step}")

    n_epoch = int(np.ceil(args.iteration / len(train_loader)))
    n_vis = 10
    epoch = 1
    loss_acc = torch.zeros((), device=device)
    window_steps = 0
    best_val_loss = float("inf")
    best_val_dc = -1.0

    num_val_batches = len(valid_loader)
    vis_val_indices = set(
        np.random.choice(np.arange(num_val_batches), size=min(n_vis, num_val_batches), replace=False).tolist()
    )

    train_iter = iter(train_loader)
    model.train()
    start = time.time()

    for itr in range(args.iteration):
        try:
            image, label = next(train_iter)
        except StopIteration:
            epoch += 1
            train_iter = iter(train_loader)
            image, label = next(train_iter)

        image = image.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            loss = model(image, label)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        loss_acc += loss.detach()
        window_steps += 1

        if (itr + 1) % args.disp_freq == 0:
            elapsed = time.time() - start
            avg_loss = (loss_acc / window_steps).item()
            print(
                f"[epoch {epoch:2d}/{n_epoch}][iter {itr + 1:4d}/{args.iteration:4d}] "
                f"lr: {args.lr:.6f} loss: {avg_loss:.6f} time: {elapsed:.2f}s"
            )
            logger([epoch, itr + 1, avg_loss, elapsed])
            writer.add_scalar("train_loss", avg_loss, itr + 1)
            writer.add_scalar("learning_rate", args.lr, itr + 1)
            loss_acc.zero_()
            window_steps = 0
            start = time.time()

        if (itr + 1) % args.show_freq == 0:
            sample_train_images = []
            vis_train_indices = np.random.choice(len(train), size=min(n_vis, len(train)), replace=True)
            model.eval()
            with torch.inference_mode(), torch.cuda.amp.autocast(enabled=use_amp):
                for idx in vis_train_indices:
                    vis_img, vis_lbl = train[idx]
                    vis_img = vis_img.unsqueeze(0).to(device, non_blocking=True)
                    out = predictor(vis_img)
                    sample_train_images.append(
                        {
                            "image": tensor2array(vis_img),
                            "label": tensor2array(out),
                            "gt": tensor2array(vis_lbl),
                        }
                    )
            model.train()

            train_vis_dir = os.path.join(args.model_save_dir, "train_screenshots")
            os.makedirs(train_vis_dir, exist_ok=True)
            visualizer(sample_train_images, os.path.join(train_vis_dir, f"iteration_{itr + 1}.png"))

        if (itr + 1) % args.valid_freq == 0:
            model.eval()
            val_loss_sum = 0.0
            val_dc_sum = 0.0
            total_samples = 0
            sample_val_images = []

            with torch.inference_mode(), torch.cuda.amp.autocast(enabled=use_amp):
                for batch_idx, (images, labels) in enumerate(tqdm.tqdm(valid_loader, desc="Validation", ncols=80)):
                    images = images.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)

                    # Compute logits once and reuse for both loss and Dice.
                    out = predictor(images)
                    val_loss_sum += loss_fun(out, labels).item()

                    pred_labels = out.argmax(dim=1).cpu().numpy()
                    gt_labels = labels.cpu().numpy()
                    batch_n = gt_labels.shape[0]
                    for i in range(batch_n):
                        val_dc_sum += dice_score_2d(gt_labels[i], pred_labels[i], n_classes=train.n_classes)
                    total_samples += batch_n

                    if batch_idx in vis_val_indices:
                        sample_val_images.append(
                            {
                                "image": tensor2array(images[:1]),
                                "label": tensor2array(out[:1]),
                                "gt": tensor2array(labels[0]),
                            }
                        )

            val_vis_dir = os.path.join(args.model_save_dir, "val_screenshots")
            os.makedirs(val_vis_dir, exist_ok=True)
            visualizer(sample_val_images, os.path.join(val_vis_dir, f"iteration_{itr + 1}.png"))

            total_val_loss = val_loss_sum / total_samples
            total_val_dc = val_dc_sum / total_samples
            print(f"Validation loss: {total_val_loss:.4f} | Validation Dice: {total_val_dc:.4f}")

            if total_val_dc > best_val_dc:
                best_val_dc = total_val_dc
                state = model.state_dict()
                torch.save(state, os.path.join(args.model_save_dir, "final_model.pth"))
                torch.save(state, os.path.join(args.model_save_dir, "best_dc_model.pth"))

            if total_val_loss < best_val_loss:
                best_val_loss = total_val_loss
                torch.save(model.state_dict(), os.path.join(args.model_save_dir, "best_loss_model.pth"))

            writer.add_scalar("val_loss", total_val_loss, itr + 1)
            writer.add_scalar("val_dc", total_val_dc, itr + 1)
            model.train()

        if (itr + 1) % 5000 == 0:
            torch.save(model.state_dict(), os.path.join(args.model_save_dir, f"model_iter{itr + 1}.pth"))


def get_dataset(
    data_root,
    image_ext,
    label_ext,
    train_patients,
    valid_patients,
    normalizer=None,
    augmentor=None,
    dataset="case-wise",
    train_aug=False,
    valid_aug=False,
):
    """Build training and validation 2D slice datasets."""
    if dataset != "slice-wise":
        raise NotImplementedError("Only slice-wise (2D) dataset is supported.")

    dtypes = OrderedDict({"image": np.float32, "label": np.int64})
    exts = OrderedDict({"image": image_ext, "label": label_ext})
    filenames = OrderedDict({"image": "{root}/{patients}", "label": "{root}/{patients}"})
    getter = partial(
        SliceImageDataset,
        root=data_root,
        classes=presets.class_list,
        dtypes=dtypes,
        exts=exts,
        normalizer=normalizer,
    )

    train = getter(patients=train_patients, filenames=filenames, augmentor=augmentor if train_aug else None)
    valid = getter(patients=valid_patients, filenames=filenames, augmentor=augmentor if valid_aug else None)
    print(f"Augmentation - train: {train_aug}, valid: {valid_aug}")
    return train, valid


def get_args():
    import argparse

    parser = argparse.ArgumentParser(description="Bayesian U-Net segmentation trainer")
    parser.add_argument("--T_0", type=int, default=5000)
    parser.add_argument("--T_mult", type=int, default=2)
    parser.add_argument("--gpu", "-g", type=int, default=0)
    parser.add_argument("--data_root", default="./experiments")
    parser.add_argument("--image_ext", default="image_*.mha")
    parser.add_argument("--label_ext", default="label_*.mha")
    parser.add_argument("--n_classes", type=int, default=5)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--iteration", type=int, default=10000)
    parser.add_argument("--train_patients", default="./id_list_trial-0_training-0.txt")
    parser.add_argument("--valid_patients", default="./id_list_trial-0_validating-0.txt")
    parser.add_argument("--img_vmin", type=float, default=0.0)
    parser.add_argument("--img_vmax", type=float, default=255.0)
    parser.add_argument("--batch_size", "-b", type=int, default=8)
    parser.add_argument("--shuffle", "-s", action="store_false")
    parser.add_argument("--valid_augment", action="store_true")
    parser.add_argument("--train_augment", action="store_true")
    parser.add_argument("--valid_freq", type=int, default=5000)
    parser.add_argument("--n_workers", type=int, default=4)
    parser.add_argument("--show_freq", type=int, default=1000)
    parser.add_argument("--disp_freq", type=int, default=10)
    parser.add_argument("--lr", "-l", type=float, default=4e-4)
    parser.add_argument("--cls_weights", default="binary")
    parser.add_argument("--dataset", type=str, default="slice-wise")
    parser.add_argument("--loss_func", type=str, default="focal", choices=["ce", "focal"])
    parser.add_argument("--freeze_upconv", action="store_true", help="Freeze up-convolutional weights")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA automatic mixed precision")
    parser.add_argument("--model_save_dir", default="./logs", help="Output directory")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    return parser.parse_args()


def main():
    args = get_args()
    print(f"GPU: {args.gpu} | Batch size: {args.batch_size}")

    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    augmentor = DataAugmentor(n_dim=2)
    augmentor.add(Flip2D(probability=0.3, axis=2))
    augmentor.add(
        Affine2D(
            probability=0.95,
            rotation=10.0,
            translate=(0.25, 0.25),
            shear=np.pi / 8.0,
            fill_mode=("constant", "nearest"),
            zoom=(0.75, 1.25),
            cval=(0.0, 0.0),
            interp_order=(1, 0),
        )
    )
    if not args.valid_augment:
        augmentor.add(Distort2D(probability=0.3, alpha=(75, 125), sigma=10, order=(3, 0)))
        augmentor.add(RandomErasing2D(probability=0.7, size=(0.02, 0.2), ratio=(1.0, 0.3), value_range=(0, 1)))

    normalizer = Normalizer(n_dim=2)
    normalizer.add(Clip2D((args.img_vmin, args.img_vmax)))

    with fixed_seed(args.seed, strict=False):
        conv_param = {
            "name": "conv",
            "kernel_size": 3,
            "stride": 1,
            "padding": 1,
            "padding_mode": "reflect",
            "initialW": {"name": "he_normal"},
            "initial_bias": {"name": "zero"},
        }
        upconv_param = {
            "name": "deconv",
            "kernel_size": 3,
            "stride": 2,
            "padding": 0,
            "initialW": {"name": "bilinear"},
            "initial_bias": {"name": "zero"},
        }
        predictor = BayesianUNet(
            ndim=2,
            in_channels=1,
            out_channels=args.n_classes,
            nlayer=args.n_layers,
            nfilter=32,
            conv_param=conv_param,
            upconv_param=upconv_param,
            norm_param={"name": "batch"},
        )
        if args.freeze_upconv:
            predictor.freeze_layers(name="upconv", recursive=True, verbose=True)

        train_patients = np.loadtxt(args.train_patients, dtype=str)
        valid_patients = np.loadtxt(args.valid_patients, dtype=str)
        train, valid = get_dataset(
            args.data_root,
            args.image_ext,
            args.label_ext,
            train_patients,
            valid_patients,
            normalizer,
            augmentor,
            args.dataset,
            args.train_augment,
            args.valid_augment,
        )

        os.makedirs(args.model_save_dir, exist_ok=True)
        save_args(args, args.model_save_dir)
        predictor.save_args(os.path.join(args.model_save_dir, "model.json"))
        normalizer.summary(os.path.join(args.model_save_dir, "normalize.json"))
        augmentor.summary(os.path.join(args.model_save_dir, "augment.json"))

        train_phase(predictor, train, valid, args)


if __name__ == "__main__":
    main()
