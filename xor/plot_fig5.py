import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RUNS = ('macflow', 'mosdot_no_shared', 'mosdot')
STUDENT = '#83A7C7'
TEACHER = '#EA9CB8'
N_POINTS = 150


def style(ax, letter):
    ax.set_xlim(-1.18, 1.18)
    ax.set_ylim(-1.18, 1.18)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xticks([-1.0, 0.0, 1.0], ['-1.0', 'a1', '1.0'])
    ax.set_yticks([-1.0, 0.0, 1.0], ['-1.0', 'a2', '1.0'])
    ax.tick_params(length=0, pad=3)
    ax.set_xlabel(f'({letter})', labelpad=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples-dir', default='samples')
    parser.add_argument('--out', default='outputs/fig5.pdf')
    args = parser.parse_args()

    runs = [np.load(Path(args.samples_dir) / f'{name}.npz') for name in RUNS]
    rng = np.random.default_rng(0)
    teachers = [r['teacher'][rng.choice(len(r['teacher']), N_POINTS, replace=False)] for r in runs]
    students = [r['student'][rng.choice(len(r['student']), N_POINTS, replace=False)] for r in runs]

    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                         'font.size': 10, 'axes.unicode_minus': False})
    fig, axes = plt.subplots(1, 4, figsize=(8.6, 2.3), dpi=200, gridspec_kw={'wspace': 0.22})
    fig.subplots_adjust(left=0.045, right=0.995, top=0.97, bottom=0.17)

    axes[0].scatter([-1.0, 1.0], [1.0, -1.0], s=30, color=STUDENT, label='dataset')
    axes[0].legend(loc='upper right', handletextpad=0.2, borderpad=0.3)
    style(axes[0], 'a')
    for ax, teacher, student, letter in zip(axes[1:], teachers, students, 'bcd'):
        ax.scatter(student[:, 0], student[:, 1], s=22, facecolors='none', edgecolors=STUDENT, linewidths=0.8,
                   label='factored', zorder=1)
        ax.scatter(teacher[:, 0], teacher[:, 1], s=14, color=TEACHER, label='joint', zorder=2)
        style(ax, letter)
    axes[3].legend(loc='upper right', handletextpad=0.2, borderpad=0.3)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
