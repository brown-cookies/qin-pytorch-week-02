

def print_numbers(results):
    names = [("trivial", "Trivial"), ("hgb", "HGB"), ("model", "My model")]
    metrics = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("pr_auc", "PR-AUC"),
        ("precision_at_k", "Prec@k"),
        ("recall_at_k", "Recall@k"),
    ]

    flat = {
        name: {**results[name], **results[name]["review"]}
        for name, _ in names
    }

    cells = {
        key: [repr(float(flat[name][key])) for name, _ in names]
        for key, _ in metrics
    }

    label_w = max(len(label) for _, label in metrics) + 2
    col_ws = [
        max([len(col_label)] + [len(cells[key][i]) for key, _ in metrics]) + 2
        for i, (_, col_label) in enumerate(names)
    ]

    header = "Metric".ljust(label_w) + "".join(
        col_label.rjust(w) for (_, col_label), w in zip(names, col_ws)
    )
    line = "-" * len(header)

    print(line)
    print(header)
    print(line)

    for key, m_label in metrics:
        row = m_label.ljust(label_w) + "".join(
            cell.rjust(w) for cell, w in zip(cells[key], col_ws)
        )
        print(row)

    print(line)

    print(
        f"\nk = {flat['model']['k']} flagged (review capacity applied to this set)")

    print("\nConfusion matrices (rows = actual, columns = predicted)")

    for name, col_label in names:
        (tn, fp), (fn, tp) = results[name]["confusion"]

        print(f"\n{col_label}")
        print(f"{'':>10}{'pred 0':>10}{'pred 1':>10}")
        print(f"{'actual 0':>10}{tn:>10}{fp:>10}")
        print(f"{'actual 1':>10}{fn:>10}{tp:>10}")


def plot_history(history):
    ...


def plot_confusion_matrix(results):
    ...
