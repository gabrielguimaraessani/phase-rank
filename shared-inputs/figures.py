from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
P = Path(__file__).resolve().parent
R = P / 'results'
navy = '#14324b'
teal = '#00786d'
clay = '#bc4b23'
muted = '#536e81'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': navy, 'axes.labelcolor': navy, 'ytick.color': muted, 'xtick.color': muted, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False, 'axes.edgecolor': '#c7d6dc', 'axes.axisbelow': True, 'xtick.major.size': 0, 'ytick.major.size': 0})
tab = pd.read_csv(R / 'checked.csv').query('rank==0').groupby('budget')[['previous', 'box', 'joint']].sum()
j = pd.read_csv(P / 'ridges/joint.csv').query('order==2').sort_values('reciprocal_h')
l = pd.read_csv(P / 'ridges/limit.csv').query('m==2').sort_values('reciprocal_h')
fig, (a, b) = plt.subplots(1, 2, figsize=(12.25, 4.9))
fig.subplots_adjust(left=0.053, right=0.982, top=0.764, bottom=0.185, wspace=0.29)
for ax in (a, b):
    ax.grid(axis='y', lw=0.7, color='#d9e3e9')
    ax.tick_params(pad=6)

def title(ax, s, t):
    ax.text(0, 1.29, s, fontsize=14.2, fontweight='bold', transform=ax.transAxes)
    ax.text(0, 1.176, t, fontsize=10.7, color=muted, transform=ax.transAxes)
title(a, '20 networks with ten outputs', 'Simplified activations out of 1,472')
title(b, 'Three units with one output', 'Uniform error in a constructed example')
for i, (c, label) in enumerate(zip(['#94aaba', navy, teal], ['Unrestricted', 'Intervals', 'Shared input'])):
    bars = a.bar(np.arange(2) + (i - 1) * 0.25, tab.iloc[:, i].values, width=0.226, color=c, label=label)
    a.bar_label(bars, fontsize=10.8, padding=4, color=navy, weight='bold')
a.set_xticks([0, 1], ['0.02', '0.10'])
a.set_ylim(0, 656)
a.set_xlabel('Tolerance per logit', labelpad=9)
a.set_yticks([0, 150, 300, 450, 600])
for arr, label, c, marker in zip([j.harmonic, j.joint_float, l.upper], ['Individual', 'Joint division', 'Optimum bound'], [clay, navy, teal], ['o', 's', 'D']):
    b.plot(np.arange(4), arr, '-', lw=2.5, c=c, marker=marker, ms=6, label=label)
b.set_yscale('log')
b.set_ylim(1.6e-16, 1.4)
b.set_yticks([1.0, 0.001, 1e-06, 1e-09, 1e-12, 1e-15])
b.set_xticks(np.arange(4), ['1/32', '1/64', '1/128', '1/256'])
b.set_xlim(-0.15, 3.15)
b.set_xlabel('Spacing h', labelpad=9)
for ax in (a, b):
    ax.legend(loc='lower left', bbox_to_anchor=(-0.01, 1.021), borderaxespad=0, ncols=3, frameon=False, handlelength=1.15, handletextpad=0.48, columnspacing=1.15, fontsize=9.5)
fig.savefig(R / 'comparison.png', dpi=186, facecolor='white')
plt.close(fig)
