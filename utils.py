from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    f1_score,
    cohen_kappa_score,
)
import numpy as np
import matplotlib.pyplot as plt
import sys
import torch


def set_all_seeds(SEED):
    # REPRODUCIBILITY
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
def print_cuda_usage():
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"CUDA Device {i}: {torch.cuda.get_device_name(i)}")
            print(f"  Total Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
            print(f"  Allocated Memory: {torch.cuda.memory_allocated(i) / 1e9:.2f} GB")
            print(f"  Cached Memory: {torch.cuda.memory_reserved(i) / 1e9:.2f} GB")


def progress_callback(current, total, name=""):
    def print_progress(name, percent):
        bar_len = 30
        done = int(bar_len * percent)
        bar = "#" * done + "-" * (bar_len - done)
        sys.stdout.write(f"\r{name[:15]:15} | {bar} | {percent*100:5.1f}%")
        sys.stdout.flush()

    if total <= 1:
        percent = 1
    else:
        percent = current / total
    print_progress(name, percent)
    if percent ==1: print()


def plot_roc(test_true, test_pred, label_name, color, linestyle, **kwargs):
    title = "" if "title" not in kwargs.keys() else kwargs["title"]
    dot_color = color if "dot_color" not in kwargs.keys() else kwargs["dot_color"]

    # Compute ROC and AUC
    val_auc = roc_auc_score(test_true, test_pred)
    fpr, tpr, thresholds = roc_curve(test_true, test_pred)

    # Optimal threshold via Youden's J
    youden_j = tpr - fpr
    optimal_idx = np.argmax(youden_j)
    optimal_fpr = fpr[optimal_idx]
    optimal_tpr = tpr[optimal_idx]
    # Plot ROC
    plt.plot(
        fpr,
        tpr,
        lw=2,
        color=color,
        linestyle=linestyle,
        label=f"{label_name} (AUC = {val_auc:.2f})",
    )

    # Mark optimal point
    plt.plot(optimal_fpr, optimal_tpr, marker="o", color=dot_color, markersize=5)
    # Diagonal reference line
    plt.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle=":")
    # Axis labels and limits
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=11)
    plt.ylabel("True Positive Rate", fontsize=11)
    plt.title(title, fontsize=12)
    # Legend below the figure
    plt.legend(
        loc="lower right", fontsize=9
    )  # , bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=9, frameon=False)
    # Grid and layout
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust space for legend


def find_optimal_kappa_threshold(y_true, y_pred):
    thresholds = np.unique(y_pred)
    kappas = []
    for t in thresholds:
        y_bin = (y_pred >= t).astype(int)
        kappa = cohen_kappa_score(y_true, y_bin)
        kappas.append(kappa)
    best_idx = np.argmax(kappas)
    return thresholds[best_idx], kappas[best_idx]


def evaluate_metrics(test_true, test_pred, model_name, verbose=False):
    # ROC Curve
    val_auc = roc_auc_score(test_true, test_pred)
    fpr, tpr, thresholds = roc_curve(test_true, test_pred)

    # Optimal threshold (Youden's J)
    youden_j = tpr - fpr
    optimal_idx = np.argmax(youden_j)
    optimal_threshold = thresholds[optimal_idx]

    # Binarize predictions at optimal threshold
    test_pred_binary = (test_pred >= optimal_threshold).astype(int)

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(test_true, test_pred_binary).ravel()

    # Sensitivity (TPR)
    sensitivity = tp / (tp + fn) if (tp + fn) != 0 else 0

    # Specificity (TNR)
    specificity = tn / (tn + fp) if (tn + fp) != 0 else 0

    # F1 Score
    f1 = f1_score(test_true, test_pred_binary)

    # Cohen's Kappa
    kappa = cohen_kappa_score(test_true, test_pred_binary)
    opt_t, opt_k = find_optimal_kappa_threshold(test_true, test_pred)
    test_pred_binary_kappa = (test_pred >= opt_t).astype(int)
    f1_kappa = f1_score(test_true, test_pred_binary_kappa)

    if verbose:
        print(f"Model: {model_name}")
        print(f"Optimal Threshold: {optimal_threshold:.3f}")
        print(f"Sensitivity (TPR): {sensitivity:.3f}")
        print(f"Specificity (TNR): {specificity:.3f}")
        print(f"F1 Score: {f1:.3f}")
        print(f"Kappa: {kappa:.3f}")
        print(f"AUC: {val_auc:.3f}")
        print(f"Optimal kappa Threshold: {opt_t:.3f}")
        print(f"Optimal kappa: {opt_k:.3f}")
        print(f"Optimal F1 from kappa: {f1_kappa:.3f}")
        print("-" * 40)

    return {
        "model": model_name,
        "auc": val_auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1,
        "kappa": opt_k,
    }

def model_eval(model, testloader):
    model.eval()
    test_true, test_pred = [] , [] 
    with torch.no_grad():    
        for jdx, data in enumerate(testloader):
            test_data, test_label, pao2_fio2, patient_id, day_id, aday, apath  = data
            test_data = test_data.cuda()
            y_pred = model(test_data)
            test_pred.append(y_pred.cpu().detach().numpy())
            test_true.append(test_label.numpy())
    test_true = np.concatenate(test_true)
    test_pred = np.concatenate(test_pred)     
    metrics = evaluate_metrics(test_true, test_pred, '', verbose=False)
    model.train()
    return metrics