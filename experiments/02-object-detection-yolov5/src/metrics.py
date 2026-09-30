"""Task 6: per-class precision, recall, AP and mAP of the validation set.

The inputs are the flattened results of one validation pass: for every
prediction we know whether it is a true positive at ten IoU thresholds
(0.50 : 0.05 : 0.95), its confidence, its predicted class, and the class of
every ground-truth object.
"""

import os

import numpy as np


def compute_ap(recall, precision):
    """Compute the average precision of one class from its PR curve."""
    # Sentinel values at both ends of the curve
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    # Precision envelope: make the curve monotonically decreasing
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    # Integrate the area under the interpolated curve (101 points, VOC2007)
    x = np.linspace(0, 1, 101)
    ap = np.trapz(np.interp(x, mrec, mpre), x)
    return ap, mpre, mrec


def smooth(y, f=0.05):
    """Box filter of width f, used to smooth a curve."""
    nf = round(len(y) * f * 2) // 2 + 1
    p = np.ones(nf // 2)
    yp = np.concatenate((p * y[0], y, p * y[-1]), 0)
    return np.convolve(yp, np.ones(nf) / nf, mode='valid')


def ap_per_class(tp, conf, pred_cls, target_cls, plot=False, save_dir='.', names=()):
    """Compute AP, precision and recall for every class that has targets.  # xyxy

    tp:         ndarray [n, 10], 1 when the prediction is a true positive at
                the matching IoU threshold, 0 otherwise
    conf:       ndarray [n], confidence of each prediction
    pred_cls:   ndarray [n], predicted class of each prediction
    target_cls: ndarray [m], class of each ground-truth object
    plot:       also save the mAP@0.5 precision-recall curve
    returns:    (nt, ap, p, r), with ap of shape [nc, 10]
    """
    # Sort the predictions by confidence, from high to low
    i = np.argsort(-conf)
    tp, conf, pred_cls = tp[i], conf[i], pred_cls[i]

    # Find the classes that really appear in the targets
    unique_classes = np.unique(target_cls)
    nc = unique_classes.shape[0]  # number of classes

    px = np.linspace(0, 1, 1000)  # x axis of the PR curve
    ap = np.zeros((nc, tp.shape[1]))
    p = np.zeros((nc, 1000))
    r = np.zeros((nc, 1000))

    for ci, c in enumerate(unique_classes):
        i = pred_cls == c
        n_l = (target_cls == c).sum()  # number of labels of class c
        n_p = i.sum()                  # number of predictions of class c
        if n_p == 0 or n_l == 0:
            continue

        # Accumulate the false positives and the true positives of class c
        fpc = (1 - tp[i]).cumsum(0)
        tpc = tp[i].cumsum(0)

        # recall = tp of class c / number of labels of class c
        recall = tpc / (n_l + 1e-16)  # recall curve
        r[ci] = np.interp(-px, -conf[i], recall[:, 0], left=0)

        # precision = tp / (tp + fp)
        precision = tpc / (tpc + fpc)  # precision curve
        p[ci] = np.interp(-px, -conf[i], precision[:, 0], left=1)

        # AP of class c at every IoU threshold
        for j in range(tp.shape[1]):
            ap[ci, j], _, _ = compute_ap(recall[:, j], precision[:, j])

    if plot:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            plt.plot(px, p.mean(0), 'b-', linewidth=2, label='precision')
            plt.plot(px, r.mean(0), 'r--', linewidth=2, label='recall')
            plt.xlabel('recall')
            plt.ylabel('precision')
            plt.legend()
            plt.savefig(os.path.join(save_dir, 'PR_curve.png'), dpi=200)
            plt.close()
        except ImportError:
            pass

    return tp.shape[1], ap, p, r


if __name__ == '__main__':
    # Self check on synthetic data
    rng = np.random.default_rng(0)
    n, m = 500, 300  # predictions, ground-truth objects
    tp = (rng.random((n, 10)) > 0.7).astype(np.float32)
    conf = rng.random(n)
    pred_cls = rng.integers(0, 3, n)
    target_cls = rng.integers(0, 3, m)
    nt, ap, p, r = ap_per_class(tp, conf, pred_cls, target_cls)
    print('classes      : %d' % nt)
    print('mAP@0.5      : %.4f' % ap[:, 0].mean())
    print('mAP@0.5:0.95 : %.4f' % ap.mean())
    f1 = 2 * p * r / (p + r + 1e-16)  # F1 curve of every class
    print('best F1      : %.4f' % smooth(f1.mean(0), 0.1).max())
