#!/usr/bin/env python3
"""Generate benchmark charts for OSF-RS.

Usage (called by bench.sh):
    python3 scripts/generate_figures.py <run_dir> <gpu_ok> <cpu_name> <gpu_name> <date>

Or standalone:
    python3 scripts/generate_figures.py bench_results/XXXXXX true "Apple M3 Max" "Apple M3 Max GPU" "2026-03-28"
"""

import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

run_dir = Path(sys.argv[1])
gpu_ok = sys.argv[2].lower() in ("true", "1", "yes")
cpu_name = sys.argv[3]
gpu_name = sys.argv[4]
date_str = sys.argv[5]

with open(run_dir / "cpu.json") as f:
    cpu_data = json.load(f)

gpu_data = None
if gpu_ok and (run_dir / "gpu.json").exists():
    try:
        with open(run_dir / "gpu.json") as f:
            gpu_data = json.load(f)
    except (json.JSONDecodeError, ValueError):
        pass

# ── Style ────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "figure.facecolor": "#1a1a2e",
    "axes.facecolor":   "#16213e",
    "axes.edgecolor":   "#e0e0e0",
    "axes.labelcolor":  "#e0e0e0",
    "text.color":       "#e0e0e0",
    "xtick.color":      "#e0e0e0",
    "ytick.color":      "#e0e0e0",
    "grid.color":       "#2a2a4a",
    "grid.alpha":       0.6,
    "font.size":        11,
    "font.family":      "sans-serif",
})

CPU_COLOR = "#4ecdc4"
GPU_COLOR = "#ff6b6b"

# ── Chart 1: Inference Latency (bar chart with error bars) ───────────────────

fig, ax = plt.subplots(figsize=(8, 5))

backends = ["CPU"]
means = [cpu_data["inference"]["mean_ms"]]
stds = [cpu_data["inference"]["std_ms"]]
colors = [CPU_COLOR]
labels_bar = [f"CPU — {cpu_name}"]

if gpu_data:
    backends.append("GPU")
    means.append(gpu_data["inference"]["mean_ms"])
    stds.append(gpu_data["inference"]["std_ms"])
    colors.append(GPU_COLOR)
    labels_bar.append(f"GPU — {gpu_name}")

x = np.arange(len(backends))
bars = ax.bar(x, means, 0.5, yerr=stds, color=colors, alpha=0.85,
              edgecolor="white", linewidth=0.5, capsize=6)

for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + max(stds)*0.3 + 2,
            f"{h:.1f} ms", ha="center", va="bottom", fontsize=11, fontweight="bold")

ax.set_ylabel("Inference Latency (ms)")
ax.set_title("OSF-RS Inference Latency — CPU vs GPU\n(12ch × 1920 samples, 64Hz × 30s epoch)",
             fontsize=13, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(labels_bar, fontsize=10)
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

if gpu_data:
    speedup = cpu_data["inference"]["mean_ms"] / gpu_data["inference"]["mean_ms"]
    faster = "GPU" if speedup > 1 else "CPU"
    ratio = speedup if speedup > 1 else 1/speedup
    ax.text(0.98, 0.95, f"{faster} is {ratio:.1f}× faster",
            transform=ax.transAxes, ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#2a2a4a", alpha=0.8))

fig.text(0.99, 0.01, date_str, ha="right", fontsize=8, alpha=0.5)
plt.tight_layout()
fig.savefig(run_dir / "inference_latency.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"  ✓ {run_dir}/inference_latency.png")

# ── Chart 2: Batch Size Scaling ──────────────────────────────────────────────

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

cpu_bs = cpu_data["batch_scaling"]
bs_sizes = [d["batch_size"] for d in cpu_bs]
cpu_total = [d["mean_ms"] for d in cpu_bs]
cpu_per = [d["per_epoch_ms"] for d in cpu_bs]

ax1.plot(bs_sizes, cpu_total, "o-", color=CPU_COLOR, linewidth=2, markersize=7, label="CPU", zorder=3)
if gpu_data:
    gpu_bs = gpu_data["batch_scaling"]
    gpu_total = [d["mean_ms"] for d in gpu_bs]
    ax1.plot(bs_sizes, gpu_total, "s-", color=GPU_COLOR, linewidth=2, markersize=7, label="GPU", zorder=3)

ax1.set_xlabel("Batch Size")
ax1.set_ylabel("Total Latency (ms)")
ax1.set_title("Total Inference Time vs Batch Size", fontsize=12, fontweight="bold")
ax1.legend(framealpha=0.8)
ax1.grid(True, alpha=0.3)
ax1.set_axisbelow(True)
ax1.set_xticks(bs_sizes)

ax2.plot(bs_sizes, cpu_per, "o-", color=CPU_COLOR, linewidth=2, markersize=7, label="CPU", zorder=3)
if gpu_data:
    gpu_per = [d["per_epoch_ms"] for d in gpu_bs]
    ax2.plot(bs_sizes, gpu_per, "s-", color=GPU_COLOR, linewidth=2, markersize=7, label="GPU", zorder=3)

ax2.set_xlabel("Batch Size")
ax2.set_ylabel("Per-Epoch Latency (ms)")
ax2.set_title("Per-Epoch Inference Time vs Batch Size", fontsize=12, fontweight="bold")
ax2.legend(framealpha=0.8)
ax2.grid(True, alpha=0.3)
ax2.set_axisbelow(True)
ax2.set_xticks(bs_sizes)

fig.suptitle("OSF-RS Batch Size Scaling (12ch × 1920 samples per epoch)",
             fontsize=13, fontweight="bold", y=1.02)
fig.text(0.99, 0.01, date_str, ha="right", fontsize=8, alpha=0.5)
plt.tight_layout()
fig.savefig(run_dir / "batch_scaling.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"  ✓ {run_dir}/batch_scaling.png")

# ── Chart 3: Channel Scaling ────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(8, 5))

cpu_cs = cpu_data["channel_scaling"]
active_ch = [d["active_channels"] for d in cpu_cs]
cpu_ch_ms = [d["mean_ms"] for d in cpu_cs]

ax.plot(active_ch, cpu_ch_ms, "o-", color=CPU_COLOR, linewidth=2, markersize=7, label="CPU", zorder=3)
if gpu_data:
    gpu_cs = gpu_data["channel_scaling"]
    gpu_ch_ms = [d["mean_ms"] for d in gpu_cs]
    ax.plot(active_ch, gpu_ch_ms, "s-", color=GPU_COLOR, linewidth=2, markersize=7, label="GPU", zorder=3)

ax.set_xlabel("Active Channels (zero-padded to 12)")
ax.set_ylabel("Latency (ms)")
ax.set_title("Channel Count Scaling\n(Always 12 input channels, varying active count)",
             fontsize=12, fontweight="bold")
ax.legend(framealpha=0.8)
ax.grid(True, alpha=0.3)
ax.set_axisbelow(True)
ax.set_xticks(active_ch)

fig.text(0.99, 0.01, date_str, ha="right", fontsize=8, alpha=0.5)
plt.tight_layout()
fig.savefig(run_dir / "channel_scaling.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"  ✓ {run_dir}/channel_scaling.png")

# ── Chart 4: Latency Distribution (box plot) ────────────────────────────────

fig, ax = plt.subplots(figsize=(8, 5))

all_data = [cpu_data["inference"]["all_ms"]]
positions = [1]
box_labels = [f"CPU\n({cpu_name})"]
box_colors = [CPU_COLOR]

if gpu_data:
    all_data.append(gpu_data["inference"]["all_ms"])
    positions.append(2)
    box_labels.append(f"GPU\n({gpu_name})")
    box_colors.append(GPU_COLOR)

bp = ax.boxplot(all_data, positions=positions, widths=0.5, patch_artist=True,
                showmeans=True, meanline=True,
                meanprops=dict(color="white", linewidth=1.5),
                medianprops=dict(color="yellow", linewidth=1.5),
                whiskerprops=dict(color="#e0e0e0"),
                capprops=dict(color="#e0e0e0"),
                flierprops=dict(markerfacecolor="#e0e0e0", markersize=5))

for patch, color in zip(bp["boxes"], box_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

ax.set_xticks(positions)
ax.set_xticklabels(box_labels, fontsize=9)
ax.set_ylabel("Latency (ms)")
ax.set_title("Inference Latency Distribution\n(12ch × 1920 samples, single epoch)",
             fontsize=13, fontweight="bold")
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

fig.text(0.99, 0.01, date_str, ha="right", fontsize=8, alpha=0.5)
plt.tight_layout()
fig.savefig(run_dir / "latency_distribution.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"  ✓ {run_dir}/latency_distribution.png")

# ── Chart 5: Load Time ──────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(6, 4))

load_labels = ["CPU"]
load_times = [cpu_data["load_ms"]]
load_colors = [CPU_COLOR]

if gpu_data:
    load_labels.append("GPU")
    load_times.append(gpu_data["load_ms"])
    load_colors.append(GPU_COLOR)

bars = ax.bar(load_labels, load_times, 0.5, color=load_colors, alpha=0.85,
              edgecolor="white", linewidth=0.5)
for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 10, f"{h:.0f} ms",
            ha="center", va="bottom", fontsize=11, fontweight="bold")

ax.set_ylabel("Load Time (ms)")
ax.set_title("Model Weight Load Time", fontsize=13, fontweight="bold")
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

fig.text(0.99, 0.01, date_str, ha="right", fontsize=8, alpha=0.5)
plt.tight_layout()
fig.savefig(run_dir / "load_time.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"  ✓ {run_dir}/load_time.png")

# ── Summary ──────────────────────────────────────────────────────────────────

print(f"\n  ╔{'═'*58}╗")
print(f"  ║  {'OSF-RS Benchmark Summary':^54}  ║")
print(f"  ╠{'═'*58}╣")
print(f"  ║  {'Backend':<30} {'Mean':>8} {'Min':>8} {'Std':>6}  ║")
print(f"  ╠{'─'*58}╣")

inf = cpu_data["inference"]
print(f"  ║  {'CPU':.<30} {inf['mean_ms']:>7.1f}  {inf['min_ms']:>7.1f}  {inf['std_ms']:>5.1f}  ║")
if gpu_data:
    inf = gpu_data["inference"]
    print(f"  ║  {'GPU':.<30} {inf['mean_ms']:>7.1f}  {inf['min_ms']:>7.1f}  {inf['std_ms']:>5.1f}  ║")
print(f"  ╚{'═'*58}╝")

if gpu_data:
    speedup = cpu_data["inference"]["mean_ms"] / gpu_data["inference"]["mean_ms"]
    faster = "GPU" if speedup > 1 else "CPU"
    ratio = speedup if speedup > 1 else 1/speedup
    print(f"\n  Speedup: {faster} is {ratio:.1f}× faster")

tp = cpu_data["throughput_epochs_sec"]
print(f"  Throughput (CPU): {tp:.1f} epochs/sec")
if gpu_data:
    tp_gpu = gpu_data["throughput_epochs_sec"]
    print(f"  Throughput (GPU): {tp_gpu:.1f} epochs/sec")

print(f"\n  All figures saved to {run_dir}/")
