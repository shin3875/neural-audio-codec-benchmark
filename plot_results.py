"""Plot quality, decoder energy, break-even thresholds and execution profiles."""
import argparse
from energy.rebuild import read
import math
from decimal import Decimal, ROUND_HALF_UP, localcontext
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter

ROOT = Path(__file__).resolve().parent
COLORS = {"EnCodec": "#287cb6", "DAC": "#fa8825", "HILCodec": "#369f43",
          "SNAC": "#d63539", "AAC-LC": "#81868a", "Opus": "#9564bc"}
INK = "#1f2933"
GPU_STACKS = ("laptop_openvino_gpu_fp16", "laptop_openvino_gpu_fp32")
plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.titlepad": 9,
                     "axes.labelsize": 10, "axes.labelpad": 6, "axes.edgecolor": INK,
                     "axes.axisbelow": True, "text.color": INK, "figure.facecolor": "white",
                     "axes.labelcolor": INK, "axes.linewidth": .75, "legend.frameon": False,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "font.family": "DejaVu Sans"})


def panel(rows, number):
    return [r for r in rows if int(r["figure"]) == number]


def log_axis(ax, ticks, lo, hi):
    ax.set_xscale("log")
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = 3, ROUND_HALF_UP
        ax.set_xticks(ticks, [str(+Decimal(str(v))) for v in ticks])
    ax.set_xlim(lo, hi)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="x", color="#b7c3cb", ls=":", lw=.75)


def bottom_key(ax, handles):
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.28),
              ncol=len(handles), fontsize=9, columnspacing=1.8, borderaxespad=0)


def quality(rows, anchor):
    music = anchor["domain"] == "music"
    fig, ax = plt.subplots(figsize=(8.5, 5.15), constrained_layout=True)
    ax.set_title("Music full-band rate–quality curves" if music else "Speech rate–quality curves (24 kHz)")
    if music:
        log_axis(ax, [.172, .517, 1.206, 1.723, 3.445, 6, 12, 24, 32, 64, 128], .15, 145)
        ax.tick_params(axis="x", labelrotation=30)
    else:
        log_axis(ax, [1.5, 3, 6, 12, 16, 18, 24, 32, 48, 64, 96], 1.34, 108)
    ax.set(xlabel="Nominal bitrate (kbps)", ylabel="ViSQOL (MOS-LQO)",
           ylim=(1.3 if music else 2, 4.8))
    ax.grid(axis="y", color="#b7c3cb", ls=":", lw=.75)
    anchor_q = float(anchor["anchor_moslqo"])
    line = ax.axhline(anchor_q, ls="--", lw=1.2, c="#565656",
                      label=f"Quality anchor ({anchor_q:.3f})")
    handles = []
    for codec in sorted({r["codec"] for r in rows}):
        series = sorted((r for r in rows if r["codec"] == codec),
                        key=lambda r: float(r["nominal_kbps"]))
        label = codec + (f' {int(series[0]["native_hz"]) / 1000:g} kHz' if music else "")
        x = [float(r["nominal_kbps"]) for r in series]
        q = [float(r["mean_moslqo"]) for r in series]
        lo = [v - float(r["ci95_low"]) for r, v in zip(series, q)]
        hi = [float(r["ci95_high"]) - v for r, v in zip(series, q)]
        handles.append(ax.errorbar(x, q, yerr=[lo, hi], color=COLORS[codec], label=label,
                                   fmt="o-", markersize=4.5, capsize=2.4, lw=1.5, elinewidth=1))
        chosen, = [k for k, r in enumerate(series) if int(r["selected"])]
        ax.plot(x[chosen], q[chosen], marker="s", ms=9, mfc="none", mec=COLORS[codec],
                mew=1.4, zorder=5)
    handles += [Line2D([], [], ls="", marker="s", mfc="none", mec=INK,
                       label="Selected operating point"), line]
    ax.legend(handles=handles, loc="lower left" if music else "upper left", ncol=2, fontsize=9)
    return fig


def codec_name(r):
    return r["codec"] + (f' ({r["cb"]} CB)' if int(r["cb"] or 0) else "")


def energy(number, rows, quality_labels):
    groups = sorted({int(r["group"]) for r in rows})
    fixed = number in (7, 8)
    title = {5: "Music full-band energy at selected operating points",
             6: "Speech energy at selected operating points (24 kHz)",
             7: "Music fixed-bitrate energy (48 kHz)",
             8: "Speech fixed-bitrate energy (24 kHz)"}
    heights = [sum(int(r["group"]) == g and r["platform"] == "Laptop" for r in rows)
               for g in groups]
    fig, axes = plt.subplots(len(groups), 2, squeeze=False, figsize=(13.5, sum(heights) * .62 + 1.55),
                             gridspec_kw={"height_ratios": heights}, constrained_layout=True)
    fig.suptitle(title[number], fontsize=14)
    ticks = [.001, .003, .01, .03, .1, .3, 1, 3, 10] + ([30] if number == 5 else [])
    for i, g in enumerate(groups):
        for col, platform in enumerate(("Laptop", "Phone")):
            ax = axes[i, col]
            if not i:
                ax.set_title(platform)
            seq = sorted((r for r in rows if int(r["group"]) == g and r["platform"] == platform),
                         key=lambda r: int(r["order"]))
            log_axis(ax, ticks, ticks[0], ticks[-1])
            ax.set_ylim(len(seq) - .5, -.5)
            if i == len(groups) - 1:
                ax.set_xlabel(r"Decoder energy, $e_{\mathrm{dec}}$ (J/source s)")
            else:
                ax.tick_params(axis="x", labelbottom=False)
            labels = []
            for k, r in enumerate(seq):
                lab = quality_labels[number, r["condition"]]
                if r["codec"] != lab["codec"] or not math.isclose(float(r["q"]), float(lab["mean_moslqo"])):
                    raise ValueError(f'Quality label mismatch for {r["condition"]}')
                name = codec_name(r)
                if number == 5:
                    name += f'  {float(r["hz"]) / 1000:g} kHz'
                labels.append(name + "\nViSQOL " + lab["display_moslqo"])
                low, med, high = (float(r[n]) for n in ("lo", "j", "hi"))
                ax.barh(k, med - ticks[0], left=ticks[0], height=.47, color=COLORS[r["codec"]],
                        edgecolor=INK, linewidth=.8)
                ax.errorbar(med, k, xerr=[[med - low], [high - med]], fmt="none",
                            ecolor=INK, capsize=3, capthick=1.3, elinewidth=1.3)
                # Keep longer route labels clear of the right frame.
                caption = f'{med:.3g} | {r["route"]}'
                inside = math.log(high / ticks[0], ticks[-1] / ticks[0]) > .65
                ax.annotate(caption, (low if inside else high, k), xytext=(-6 if inside else 6, 0),
                            textcoords="offset points", ha="right" if inside else "left", va="center",
                            fontsize=9, color=(INK if r["codec"] == "DAC" else "white") if inside else INK)
                if k and not int(r["cb"] or 0) and int(seq[k-1]["cb"] or 0):
                    ax.axhline(k - .5, color="#59636d", lw=.8)
            ax.set_yticks(range(len(seq)), labels)
            if col:
                ax.tick_params(axis="y", labelleft=False)
            elif fixed:
                ax.set_ylabel(f"{g} kbps", labelpad=12)
    return fig


def breakeven(rows, selected):
    platform, domain = rows[0]["platform"], rows[0]["domain"]
    music = domain == "music"
    conditions = list(dict.fromkeys(r["neural_condition"] for r in rows))
    refs = list(dict.fromkeys(r["ref_condition"] for r in rows))
    bars = {r["condition"]: r for r in selected if r["platform"] == platform}
    pairs = {(r["neural_condition"], r["ref_condition"]): r for r in rows}
    fig, ax = plt.subplots(figsize=(9.7, 4.2 if music else 3.5))
    fig.subplots_adjust(bottom=.32, top=.88, left=.30, right=.98)
    ax.set_title(f"{domain.capitalize()} break-even ({platform})")
    xmax = 200 if music else 100
    log_axis(ax, [1, 3, 10, 30, 100], 1 if music else .3, xmax)
    ax.grid(which="minor", axis="x", ls=":", color="#dde3e8", lw=.6)
    ax.set_xlabel(r"Transmission-energy coefficient $\alpha_N$ (mJ/kbit)")
    ax.set_ylim(len(conditions) - .5, -.5)
    handles = []
    for i, ref in enumerate(refs):
        base = bars[ref]
        label = f'vs. {base["codec"]} {float(base["nominal_kbps"]):g} kbps'
        style = dict(color="#70b86a", hatch="") if base["codec"] == "AAC-LC" else dict(color="#549bcc", hatch="//")
        handles.append(Patch(facecolor=style["color"], hatch=style["hatch"], edgecolor=INK, label=label))
        for k, condition in enumerate(conditions):
            x = float(pairs[condition, ref]["alpha"])
            y = k + (i - (len(refs) - 1) / 2) * .36
            ax.barh(y, xmax - x, left=x, height=.30 if music else .40, edgecolor=INK, lw=.8, **style)
            ax.plot(x, y, "o", ms=5, mfc="white", mec=INK)
            ax.annotate(f"{x:.3g}", (x, y), xytext=(-5, 0), textcoords="offset points",
                        ha="right", va="center")
    labels = []
    for c in conditions:
        r = bars[c]
        hz = f'   {float(r["hz"]) / 1000:g} kHz' if music else ""
        labels.append(f'{codec_name(r)}{hz}\nViSQOL {float(r["q"]):.2f}   {r["route"]}')
    ax.set_yticks(range(len(labels)), labels)
    handles.append(Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=5,
                          label=r"Break-even threshold $\alpha^*$"))
    bottom_key(ax, handles)
    return fig


def runtime(rows):
    families = ["EnCodec", "DAC", "HILCodec", "SNAC"]
    stacks = ["laptop_openvino_cpu_fp32", *GPU_STACKS, "laptop_openvino_npu_fp16",
              "laptop_onnxruntime_cpu_fp32"]
    data = {(r["codec_family"], r["stack"]): r for r in rows}
    cells = [[data[f.lower(), s] for s in stacks] for f in families]
    values = [[float(r["energy_geomean"]) for r in line] for line in cells]
    fig, ax = plt.subplots(figsize=(8.8, 4.9), constrained_layout=True)
    image = ax.imshow(values, norm=LogNorm(vmin=.075, vmax=10), aspect="auto", cmap="viridis")
    for i, line in enumerate(cells):
        for j, r in enumerate(line):
            ax.text(j, i, r["display"], ha="center", va="center",
                    color="white" if image.norm(values[i][j]) < .48 else "#111111")
    ax.set_yticks(range(4), families)
    ax.set_xticks(range(5), ["OV CPU", "OV GPU\nFP16", "OV GPU\nFP32", "OV NPU", "ORT CPU"])
    ax.set(title="Laptop execution-path energy", xlabel="Requested runtime/device path", ylabel="Codec family")
    fig.colorbar(image, ax=ax, label=r"Geometric mean of $e_{\mathrm{dec}}$ (J/decoded s)", pad=.03)
    return fig


def fallback(rows):
    families = ["SNAC", "HILCodec", "EnCodec", "DAC"]
    data = {(r["codec_family"], r["stack"]): r for r in rows}
    fig, ax = plt.subplots(figsize=(8.7, 4.2), constrained_layout=True)
    ax.set(title="Laptop OpenVINO GPU fallback", xlabel="Non-target execution time (%)",
           xlim=(0, 100), ylim=(3.5, -.5))
    ax.set_yticks(range(4), families)
    ax.grid(axis="x", color="#b7c3cb", ls=":", lw=.75)
    for i, stack in enumerate(GPU_STACKS):
        for k, family in enumerate(families):
            r = data[family.lower(), stack]
            value, y = float(r["fallback_percent"]), k + (.17 if not i else -.17)
            ax.barh(y, value, height=.34, color=("#2679af", "#f08a25")[i], edgecolor=INK,
                    linewidth=.8, label=("FP16", "FP32")[i] if k == 0 else None)
            ax.text(value - 1 if value > 92 else value + 1, y, r["display"],
                    va="center", ha="right" if value > 92 else "left",
                    color="white" if value > 92 else INK)
    ax.legend(loc="upper right", ncol=2, bbox_to_anchor=(1, 1.02))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--results", type=Path, default=ROOT)
    args = parser.parse_args()
    curves = read(args.results / "quality/curves.csv")
    anchors = {int(r["figure"]): r for r in read(args.results / "quality/anchors.csv")}
    labels = {(int(r["figure"]), r["condition"]): r for r in read(ROOT / "quality/figure_labels.csv")}
    bars = read(args.results / "energy/bars.csv")
    thresholds = read(args.results / "energy/thresholds.csv")
    energy_by_path = read(args.results / "runtime/fig13.csv")
    pct = read(args.results / "runtime/fig14.csv")
    args.out.mkdir(parents=True, exist_ok=False)
    for num in range(3, 15):
        if num <= 4:
            fig = quality(panel(curves, num), anchors[num])
        elif num <= 8:
            fig = energy(num, panel(bars, num), labels)
        elif num <= 12:
            fig = breakeven(panel(thresholds, num), panel(bars, 5 if num <= 10 else 6))
        elif num == 13:
            fig = runtime(energy_by_path)
        else:
            fig = fallback(pct)
        target = args.out / f"fig{num:02d}.png"
        with target.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=200, bbox_inches="tight", pad_inches=.08)
        plt.close(fig)
        print(target)


if __name__ == "__main__":
    main()
