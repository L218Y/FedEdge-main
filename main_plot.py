#!/usr/bin/env python
"""Plot training curves from saved HDF5 results.

This script replaces the old hardcoded plotting blocks with a command-line
interface that supports all datasets: Mnist, Omniglot, METRLA,
TrafficSynthetic, Cifar10, and Synthetic.

Usage examples:
  python3 main_plot.py --dataset Mnist --numusers 5 --num_glob_iters 800 \
      --plot_latency
  python3 main_plot.py --dataset METRLA --numusers 5 --num_glob_iters 400 \
      --algorithms FedAvg FedAvg_Fog PerAvg PerAvg_Fog --plot_latency
  python3 main_plot.py --dataset Omniglot --numusers 5 --num_glob_iters 400

The script reads averaged HDF5 files from results/ that were produced by
average_data() in utils/plot_utils.py. Each file is named:
    <Dataset>_<Algorithm>_<lr>_<beta>_<lamda>_<numusers>u_<batch_size>b_<loc_ep>[_<K>_<plr>]_avg.h5
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
from utils.plot_utils import simple_read_data, average_smooth, get_label_name

plt.rcParams.update({'font.size': 14})

DATASET_TITLES = {
    'Mnist': 'MNIST',
    'Omniglot': 'Omniglot',
    'METRLA': 'METR-LA',
    'TrafficSynthetic': 'Traffic (Synthetic)',
    'Cifar10': 'CIFAR-10',
    'Synthetic': 'Synthetic',
}

LINESTYLES = ['-', '--', '-.', ':', '-', '--']
MARKERS = ["o", "v", "s", "*", "x", "P"]
COLORS = ['tab:blue', 'tab:green', 'r', 'darkorange', 'tab:brown', 'm']


def _build_alg_filename(dataset, algorithm, learning_rate, beta, lamda,
                        numusers, batch_size, loc_ep, k, personal_learning_rate):
    """Reconstruct the HDF5 filename that average_data() writes."""
    if algorithm in ("PerAvg",):
        alg_key = "PerAvg_p"
    elif algorithm in ("PerAvg_Fog",):
        alg_key = "PerAvg_Fog_p"
    elif algorithm in ("pFedMe",):
        alg_key = "pFedMe_p"
    else:
        alg_key = algorithm

    string_lr = str(learning_rate) + "_" + str(beta) + "_" + str(lamda)
    fname = dataset + "_" + alg_key + "_" + string_lr + "_" + str(numusers) + "u" + "_" + str(batch_size) + "b" + "_" + str(loc_ep)
    if algorithm in ("pFedMe", "pFedMe_p"):
        fname = fname + "_" + str(k) + "_" + str(personal_learning_rate)
    fname = fname + "_avg"
    return fname


def _plot_curves(curves, algorithms, ylabel, xlabel, title, savepath,
                markevery=0.2, yfmt=None, ylim=None):
    """Plot a generic multi-line curve figure."""
    n = len(algorithms)
    plt.figure(figsize=(5, 5))
    plt.grid(True)
    for i in range(n):
        data = curves[i]
        if data is not None:
            label = get_label_name(algorithms[i]) if algorithms[i] not in DATASET_TITLES else algorithms[i]
            plt.plot(data[1:], linestyle=LINESTYLES[i % len(LINESTYLES)],
                     label=label, linewidth=1, color=COLORS[i % len(COLORS)],
                     marker=MARKERS[i % len(MARKERS)], markevery=markevery,
                     markersize=5)
    plt.legend(loc='best')
    plt.ylabel(ylabel)
    plt.xlabel(xlabel)
    if title:
        plt.title(title)
    if yfmt:
        plt.gca().yaxis.set_major_formatter(StrMethodFormatter(yfmt))
    if ylim:
        plt.ylim(ylim)
    plt.savefig(savepath, bbox_inches='tight')
    plt.close()
    print("Saved: {}".format(savepath))


def plot_results(dataset, algorithms, numusers, num_glob_iters, learning_rate,
                 beta, lamda, batch_size, loc_ep, k, personal_learning_rate,
                 plot_latency=False, output_dir='.'):
    """Read averaged HDF5 files and generate comparison figures."""
    title = DATASET_TITLES.get(dataset, dataset)
    prefix = dataset.upper()
    n = len(algorithms)

    train_loss_list = []
    glob_acc_list = []
    latency_list = []
    found = []

    for i in range(n):
        if isinstance(learning_rate, list):
            lr_i = learning_rate[i]
        else:
            lr_i = learning_rate
        if isinstance(beta, list):
            beta_i = beta[i]
        else:
            beta_i = beta
        if isinstance(lamda, list):
            lamda_i = lamda[i]
        else:
            lamda_i = lamda
        if isinstance(batch_size, list):
            bs_i = batch_size[i]
        else:
            bs_i = batch_size
        if isinstance(loc_ep, list):
            le_i = loc_ep[i]
        else:
            le_i = loc_ep
        if isinstance(k, list):
            k_i = k[i]
        else:
            k_i = k
        if isinstance(personal_learning_rate, list):
            plr_i = personal_learning_rate[i]
        else:
            plr_i = personal_learning_rate

        alg_name = _build_alg_filename(dataset, algorithms[i], lr_i, beta_i,
                                        lamda_i, numusers, bs_i, le_i, k_i, plr_i)
        result_path = os.path.join('results', alg_name + '.h5')
        if not os.path.exists(result_path):
            print("WARNING: result file not found: {}".format(result_path))
            train_loss_list.append(None)
            glob_acc_list.append(None)
            latency_list.append(None)
            found.append(False)
            continue

        train_acc, train_loss, glob_acc, global_latency = simple_read_data(alg_name)
        glob_acc = average_smooth(glob_acc.reshape(1, -1), window='flat')[0]
        train_loss = average_smooth(train_loss.reshape(1, -1), window='flat')[0]
        train_acc = average_smooth(train_acc.reshape(1, -1), window='flat')[0]
        if global_latency is not None:
            global_latency = average_smooth(global_latency.reshape(1, -1), window='flat')[0]
        train_loss_list.append(train_loss[:num_glob_iters])
        glob_acc_list.append(glob_acc[:num_glob_iters])
        latency_list.append(global_latency[:num_glob_iters] if global_latency is not None else None)
        found.append(True)
        print("Loaded: {} (max test acc = {:.4f})".format(alg_name, glob_acc[:num_glob_iters].max()))

    if not any(found):
        print("ERROR: no result files were found. Run training first with main.py.")
        return

    suffix = "_{}_{}u".format(dataset, numusers)

    _plot_curves(train_loss_list, algorithms, 'Training Loss', 'Global rounds',
                 title, os.path.join(output_dir, prefix + suffix + '_train_loss.png'),
                 yfmt='{x:,.2f}')

    _plot_curves(glob_acc_list, algorithms, 'Test Accuracy', 'Global rounds',
                 title, os.path.join(output_dir, prefix + suffix + '_test_acc.png'))

    if plot_latency and any(l is not None for l in latency_list):
        _plot_curves(latency_list, algorithms, 'Total Latency', 'Global rounds',
                     title, os.path.join(output_dir, prefix + suffix + '_latency.png'))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot FedEdge training curves from saved HDF5 results.")
    parser.add_argument("--dataset", type=str, default="Mnist",
                        choices=["Mnist", "Omniglot", "METRLA", "TrafficSynthetic", "Cifar10", "Synthetic"])
    parser.add_argument("--algorithms", nargs='+', type=str,
                        default=["FedAvg", "FedAvg_Fog", "PerAvg", "PerAvg_Fog"],
                        help="Algorithms to compare (must match HDF5 filenames in results/).")
    parser.add_argument("--numusers", type=int, default=5)
    parser.add_argument("--num_glob_iters", type=int, default=800)
    parser.add_argument("--learning_rate", type=float, default=0.005)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--lamda", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--loc_ep", type=int, default=1)
    parser.add_argument("--K", type=int, default=5)
    parser.add_argument("--personal_learning_rate", type=float, default=0.1)
    parser.add_argument("--plot_latency", action='store_true', help="Also plot total latency curves.")
    parser.add_argument("--output_dir", type=str, default='.', help="Directory to save figures.")
    args = parser.parse_args()

    print("=" * 60)
    print("Plotting results for dataset: {}".format(args.dataset))
    print("Algorithms: {}".format(args.algorithms))
    print("=" * 60)

    plot_results(
        dataset=args.dataset,
        algorithms=args.algorithms,
        numusers=args.numusers,
        num_glob_iters=args.num_glob_iters,
        learning_rate=args.learning_rate,
        beta=args.beta,
        lamda=args.lamda,
        batch_size=args.batch_size,
        loc_ep=args.loc_ep,
        k=args.K,
        personal_learning_rate=args.personal_learning_rate,
        plot_latency=args.plot_latency,
        output_dir=args.output_dir,
    )