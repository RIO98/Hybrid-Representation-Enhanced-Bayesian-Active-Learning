import numpy as np


def dice_score_2d(y_true, y_pred, n_classes=5):
    """Compute mean foreground Dice score across classes 1..n_classes-1."""
    dice_scores = np.empty(n_classes - 1, dtype=np.float64)
    for idx, class_idx in enumerate(range(1, n_classes)):
        true_mask = y_true == class_idx
        pred_mask = y_pred == class_idx
        union = int(np.count_nonzero(true_mask)) + int(np.count_nonzero(pred_mask))
        if union == 0:
            dice_scores[idx] = 1.0
        else:
            intersection = int(np.count_nonzero(true_mask & pred_mask))
            dice_scores[idx] = (2.0 * intersection) / (union + 1e-7)
    return float(dice_scores.mean())


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 5, (10, 256, 256))
    y_pred = rng.integers(0, 5, (10, 256, 256))
    print("Mean foreground Dice:", dice_score_2d(y_true, y_pred))
