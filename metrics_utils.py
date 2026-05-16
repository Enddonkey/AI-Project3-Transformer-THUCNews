# coding: UTF-8
import numpy as np


def accuracy_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if y_true.size == 0:
        return 0.0
    return float((y_true == y_pred).sum() / y_true.size)


def confusion_matrix(y_true, y_pred, labels=None):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if labels is None:
        max_label = int(max(y_true.max(initial=0), y_pred.max(initial=0)))
        labels = list(range(max_label + 1))
    label_to_index = {label: i for i, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for true, pred in zip(y_true, y_pred):
        if true in label_to_index and pred in label_to_index:
            matrix[label_to_index[true], label_to_index[pred]] += 1
    return matrix


def classification_report(y_true, y_pred, target_names=None, digits=4):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if target_names is None:
        n_classes = int(max(y_true.max(initial=0), y_pred.max(initial=0))) + 1
        target_names = [str(i) for i in range(n_classes)]
    labels = list(range(len(target_names)))
    matrix = confusion_matrix(y_true, y_pred, labels)
    rows = []
    precisions, recalls, f1s, supports = [], [], [], []
    for i, name in enumerate(target_names):
        tp = matrix[i, i]
        fp = matrix[:, i].sum() - tp
        fn = matrix[i, :].sum() - tp
        support = matrix[i, :].sum()
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        supports.append(support)
        rows.append((name, precision, recall, f1, support))

    accuracy = accuracy_score(y_true, y_pred)
    total = int(np.sum(supports))
    macro = (float(np.mean(precisions)), float(np.mean(recalls)), float(np.mean(f1s)))
    weighted = _weighted_average(precisions, recalls, f1s, supports)

    name_width = max(9, max(len(str(name)) for name in target_names) + 2)
    head = f"{'':>{name_width}} {'precision':>10} {'recall':>10} {'f1-score':>10} {'support':>10}"
    lines = [head, ""]
    for name, precision, recall, f1, support in rows:
        lines.append(
            f"{name:>{name_width}} {precision:>10.{digits}f} "
            f"{recall:>10.{digits}f} {f1:>10.{digits}f} {support:>10d}"
        )
    lines.extend([
        "",
        f"{'accuracy':>{name_width}} {'':>10} {'':>10} {accuracy:>10.{digits}f} {total:>10d}",
        f"{'macro avg':>{name_width}} {macro[0]:>10.{digits}f} {macro[1]:>10.{digits}f} {macro[2]:>10.{digits}f} {total:>10d}",
        f"{'weighted avg':>{name_width}} {weighted[0]:>10.{digits}f} {weighted[1]:>10.{digits}f} {weighted[2]:>10.{digits}f} {total:>10d}",
    ])
    return "\n".join(lines)


def _weighted_average(precisions, recalls, f1s, supports):
    total = float(np.sum(supports))
    if total == 0:
        return 0.0, 0.0, 0.0
    weights = np.asarray(supports, dtype=float) / total
    return (
        float(np.sum(np.asarray(precisions) * weights)),
        float(np.sum(np.asarray(recalls) * weights)),
        float(np.sum(np.asarray(f1s) * weights)),
    )
