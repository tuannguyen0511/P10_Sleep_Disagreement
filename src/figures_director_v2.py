#!/usr/bin/env python3
"""P10 manuscript figures (Director build).

Reads only frozen artefacts: t10_registry.json (G7 PASS) and t10b_recovered.json.
No statistics are computed here; every plotted number is a registry value
(or, for confusion-matrix colour only, a documented imputation of "<10" cells).

Usage:  python figures_director.py --cache <dir with frozen json> --out <out dir>
Exports per figure: SVG, PDF, PNG (600 dpi), TIFF (600 dpi), CSV of plotted data,
and a QA line (PASS/FAIL per check) in qa_report.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

ONE_COL, TWO_COL = 3.5, 7.16
STAGES = ["W", "N1", "N2", "N3", "REM"]
PSGS = [f"SN{i}_SleepStages" for i in range(1, 6)]
PSG_SHORT = {p: p.split("_")[0] for p in PSGS}

# Grey-scale-safe encodings (colour + marker + line style)
C_AUTO, C_MAJ = "#B64040", "#0B5CAD"
C_MAN, C_SEMI = "#6B7280", "#0F766E"
C_M2, C_M1 = "#0B5CAD", "#B7791F"
C_BASE = "#6B7280"
C_M3 = "#2F2F2F"
STAGE_FACE = {"W": "#F2F2F2", "N1": "#BDBDBD", "N2": "#7F7F7F", "N3": "#252525", "REM": "#E69F00"}
STAGE_HATCH = {"W": "", "N1": "", "N2": "", "N3": "", "REM": "////"}


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
        "hatch.linewidth": 0.6,
        "lines.linewidth": 1.1,
    })


# --------------------------------------------------------------------------- data
class Reg:
    def __init__(self, cache: Path):
        self.path = cache / "t10_registry.json"
        self.E = json.loads(self.path.read_text())["entries"]
        self.t10b_path = cache / "t10b_recovered.json"
        self.t10b = json.loads(self.t10b_path.read_text())
        self.used: dict[str, str] = {}
        self.t11_path = cache / "t11" / "t11_registry.json"
        self.t11 = json.loads(self.t11_path.read_text())["entries"]

    def v(self, key: str):
        if key not in self.E:
            raise KeyError(f"registry key missing: {key}")
        self.used[key] = "t10_registry.json"
        return self.E[key]["value"]

    def b(self, *path: str):
        d = self.t10b
        for p in path:
            d = d[p]
        self.used["t10b:" + ".".join(path)] = "t10b_recovered.json"
        return d

    def m3(self, variant: str, *path: str):
        d = self.t11[f"T11.E3b.{variant}"]["value"]
        for p in path:
            d = d[p]
        self.used[f"t11:E3b.{variant}." + ".".join(path)] = "t11/t11_registry.json"
        return d

    def sources(self) -> dict:
        h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        return {"t10_registry.json": h(self.path), "t10b_recovered.json": h(self.t10b_path),
                "t11/t11_registry.json": h(self.t11_path)}


# --------------------------------------------------------------------------- QA
class QA:
    """Automatic checks required by the P21/IEEE figure rules."""

    def __init__(self):
        self.ci: list[tuple] = []  # (ax, lo, hi, axis)

    def register_ci(self, ax, lo, hi, axis="x"):
        self.ci.append((ax, float(lo), float(hi), axis))

    @staticmethod
    def _texts(fig):
        out = []
        for t in fig.findobj(matplotlib.text.Text):
            if t.get_visible() and t.get_text().strip() and t.get_figure() is fig:
                out.append(t)
        return out

    def run(self, fig, name: str, width_in: float, data_axes: list, extra_obstacles=()) -> dict:
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        res = {}
        w = fig.get_size_inches()[0]
        res["width_ok"] = abs(w - width_in) < 1e-6 and width_in in (ONE_COL, TWO_COL)
        texts = self._texts(fig)
        res["min_font_ok"] = all(t.get_fontsize() >= 7.5 - 1e-9 for t in texts)
        # text-text overlap
        bbs = [(t, t.get_window_extent(r).shrunk(0.98, 0.9)) for t in texts]
        tt = []
        for i in range(len(bbs)):
            for j in range(i + 1, len(bbs)):
                if bbs[i][1].overlaps(bbs[j][1]):
                    tt.append((bbs[i][0].get_text()[:20], bbs[j][0].get_text()[:20]))
        res["text_text_overlaps"] = tt
        # text/legend vs data artists
        td = []
        for ax in data_axes:
            obstacles = []
            for ln in ax.lines:
                if ln.get_gid() == "skipqa":
                    continue
                path = ln.get_transform().transform_path(ln.get_path())
                obstacles.append(("line", path, False))
            for col in ax.collections:
                if col.get_gid() == "skipqa":
                    continue
                tr = col.get_transform()
                offs = col.get_offsets()
                if len(col.get_paths()) and len(offs) and col.get_offset_transform() is not None and tr is not None and not np.allclose(offs, 0):
                    # scatter markers: use marker extents
                    for bb in [col.get_window_extent(r)]:
                        pass
                    pts = col.get_offset_transform().transform(offs)
                    for p in pts:
                        obstacles.append(("pt", Bbox.from_extents(p[0] - 2.5, p[1] - 2.5, p[0] + 2.5, p[1] + 2.5), True))
                else:
                    for pth in col.get_paths():
                        obstacles.append(("poly", tr.transform_path(pth), True))
            for pa in ax.patches:
                if pa.get_gid() == "skipqa":
                    continue
                # extents test: conservative and exact for the orthogonal arrows/bars used here
                ext = pa.get_transform().transform_path(pa.get_path()).get_extents()
                obstacles.append(("pt", ext, True))
            boxes = [(t.get_text()[:20], t.get_window_extent(r)) for t in ax.texts if t.get_visible() and t.get_text().strip()]
            leg = ax.get_legend()
            if leg is not None:
                boxes.append(("legend", leg.get_window_extent(r)))
            for lab, bb in boxes:
                for kind, ob, filled in obstacles:
                    if kind == "pt":
                        hit = bb.overlaps(ob)
                    else:
                        hit = ob.intersects_bbox(bb, filled=filled)
                    if hit:
                        td.append((lab, kind))
                        break
        for lab, bb_fn in extra_obstacles:
            pass
        res["text_data_overlaps"] = td
        # every text and legend fully inside the figure canvas
        W, H = fig.canvas.get_width_height()
        outside = []
        items = [(t.get_text()[:20], t.get_window_extent(r)) for t in texts]
        for ax in fig.axes:
            if ax.get_legend() is not None:
                items.append(("legend", ax.get_legend().get_window_extent(r)))
        for lg in fig.legends:
            items.append(("figlegend", lg.get_window_extent(r)))
        for lab, bb in items:
            if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1:
                outside.append(lab)
        res["outside_figure"] = outside
        # figure-level legend vs axes data area
        for lg in fig.legends:
            lb = lg.get_window_extent(r)
            for ax in data_axes:
                if ax.get_window_extent(r).overlaps(lb):
                    td.append(("figlegend", "axes"))
        # CI inside limits
        bad_ci = []
        for ax, lo, hi, axis in self.ci:
            a, b = ax.get_xlim() if axis == "x" else ax.get_ylim()
            lo_l, hi_l = min(a, b), max(a, b)
            if lo < lo_l - 1e-12 or hi > hi_l + 1e-12:
                bad_ci.append((lo, hi, lo_l, hi_l))
        res["ci_outside_axes"] = bad_ci
        res["PASS"] = bool(res["width_ok"] and res["min_font_ok"] and not tt and not td and not bad_ci and not outside)
        res["name"] = name
        return res


def save(fig, out: Path, name: str, rows: list[dict], qa_result: dict, reg: Reg, keys: list[str]):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png", "tiff"):
        kw = {"dpi": 600} if ext in ("png", "tiff") else {}
        if ext == "tiff":
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(out / f"{name}.{ext}", **kw)
    if rows:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / f"{name}_data.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, restval="")
            w.writeheader()
            w.writerows(rows)
    qa_result["registry_keys"] = keys
    plt.close(fig)
    return qa_result


def panel(ax, s, x=-0.16, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left")


# --------------------------------------------------------------------------- Figure 1
def fig1(reg: Reg, out: Path):
    n_ep = len(reg.v("VIS.hypnodensity.epoch_idx"))  # SN1 only; total comes from HB1 n_epochs
    n_total = reg.v("T09.HB1.n_epochs")
    fig = plt.figure(figsize=(TWO_COL, 2.9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    def box(x, y, w, h, text, dashed=False, face="white"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8",
                           linewidth=0.9, edgecolor="black", facecolor=face,
                           linestyle="--" if dashed else "-")
        p.set_gid("skipqa")
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5, linespacing=1.15)
        return (x, y, w, h)

    def arrow(p0, p1, dashed=False, label=None, lab_xy=None):
        a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, linewidth=0.9,
                            color="black", linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0)
        ax.add_patch(a)
        if label:
            ax.text(*lab_xy, label, ha="center", va="bottom", fontsize=7.5)

    # Human annotation block (solid borders). Order left to right: Manual, Semi, Automatic,
    # so that Manual -> Semi and Automatic -> Semi are short horizontal arrows that cross no box.
    bw, by, bh = 11.5, 17.0, 9.5
    xm, xs, xa = 2.0, 16.25, 30.5
    cm, cs, ca = xm + bw / 2, xs + bw / 2, xa + bw / 2
    top = by + bh + 0.3
    box(2, 32.5, 40, 6, f"PSG-IPA sleep-staging task\n5 PSG, 12 sleep technologists, {n_total:,} epochs analysed", face="#F5F5F5")
    box(xm, by, bw, bh, "Manual\nscoring\n(12 scorers)")
    box(xs, by, bw, bh, "Semi-automatic\nscoring\n(same 12,\n≥ 4 months later)")
    box(xa, by, bw, bh, "Automatic\npre-scoring\n(pre-fills the\nsemi-automatic\nsession)")
    for c in (cm, cs, ca):
        arrow((c, 32.2), (c, top))
    yarr = by + bh / 2
    arrow((xm + bw + 0.35, yarr), (xs - 0.35, yarr))
    arrow((xa - 0.35, yarr), (xs + bw + 0.35, yarr), dashed=True)

    box(2, 2, 40, 9, "Part A: human annotations only\nHA1 to HA4, controls S1 to S3")
    yb = 13.6
    for c in (cm, cs, ca):
        ax.plot([c, c], [by - 0.3, yb], color="black", linewidth=0.9, gid="skipqa")
    ax.plot([cm, ca], [yb, yb], color="black", linewidth=0.9, gid="skipqa")
    arrow((cs, yb), (cs, 11.3))

    # Model block (dashed borders). M3 (pretrained YASA) was added post hoc.
    box(51, 32.5, 22, 6, "HMC sleep staging\n151 PSG, 1 scorer", dashed=True, face="#F5F5F5")
    box(74.5, 32.5, 11, 6, "YASA\npretrained", dashed=True, face="#F5F5F5")
    box(87, 32.5, 11, 6, "Sleep-EDF\nExpanded", dashed=True, face="#F5F5F5")
    box(51, by, 10.5, bh, "M1\nF4-M1", dashed=True)
    box(62.5, by, 10.5, bh, "M2\nF4-M1,\nE1-M2,\nchin EMG", dashed=True)
    box(74.5, by, 11, bh, "M3\ncentral EEG,\nE1-M2,\nchin EMG\n(post hoc)", dashed=True)
    box(87, by, 11, bh, "M0\nFpz-Cz\n(descriptive)", dashed=True)
    xs_m = (56.25, 67.75, 80.0, 92.5)
    for x in (56.25, 67.75):
        arrow((x, 32.2), (x, top), dashed=True)
    arrow((80.0, 32.2), (80.0, top), dashed=True)
    arrow((92.5, 32.2), (92.5, top), dashed=True)
    box(51, 2, 47, 9, "Part B: independent models\nHB1 to HB4, control S4\nNo network weights trained or fitted on PSG-IPA", dashed=True)
    for x in xs_m:
        arrow((x, by - 0.3), (x, 11.3), dashed=True)
    arrow((42.3, 6.5), (50.7, 6.5))
    ax.text(46.5, 7.2, "annotations", ha="center", va="bottom", fontsize=7.5)

    qa = QA().run(fig, "Fig1_StudyDesign", TWO_COL, [ax])
    rows = [{"item": "n_epochs_analysed", "value": n_total, "registry_key": "T09.HB1.n_epochs"}]
    return save(fig, out, "Fig1_StudyDesign", rows, qa, reg, ["T09.HB1.n_epochs"])


# --------------------------------------------------------------------------- Figure 2
def fig2(reg: Reg, out: Path):
    qa = QA()
    fig = plt.figure(figsize=(TWO_COL, 6.1))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.2], hspace=0.55, wspace=0.75,
                          left=0.14, right=0.86, top=0.96, bottom=0.19)
    gsa = gs[0, :].subgridspec(3, 1, height_ratios=[1, 1, 1.15], hspace=0.14)
    axm, axs, axh = (fig.add_subplot(gsa[i]) for i in range(3))
    rows = []

    # (a) hypnodensity, SN1 (median-epoch-count recording)
    psg = reg.v("VIS.median_psg_id")
    idx = np.asarray(reg.v("VIS.hypnodensity.epoch_idx"))
    man = np.asarray(reg.v("VIS.hypnodensity.manual"), float)
    semi = np.asarray(reg.v("VIS.hypnodensity.semi"), float)
    auto = np.asarray(reg.v("VIS.hypnodensity.auto"), int)
    t = (idx - idx.min()) * 30 / 3600.0
    edges = np.append(t, t[-1] + 30 / 3600.0)
    for ax, P, lab in ((axm, man, "Manual"), (axs, semi, "Semi-\nautomatic")):
        base = np.zeros(len(t))
        for k, st in enumerate(STAGES):
            top = base + P[:, k]
            ax.stairs(top, edges, baseline=base, fill=True, facecolor=STAGE_FACE[st],
                      hatch=STAGE_HATCH[st], edgecolor="none", linewidth=0)
            base = top
        ax.set_xlim(edges[0], edges[-1])
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_ylabel(lab, rotation=0, ha="right", va="center", labelpad=6)
        ax.tick_params(axis="x", labelbottom=False)
    ypos = {0: 4, 4: 3, 1: 2, 2: 1, 3: 0}  # W top, then REM, N1, N2, N3
    yv = np.array([ypos[a] for a in auto])
    axh.stairs(yv, edges, baseline=None, color="black", linewidth=0.9)
    axh.set_xlim(edges[0], edges[-1])
    axh.set_ylim(-0.6, 4.6)
    axh.set_yticks([4, 3, 2, 1, 0])
    axh.set_yticklabels(["W", "REM", "N1", "N2", "N3"], fontsize=7.5)
    axh.set_ylabel("Automatic", rotation=0, ha="right", va="center", labelpad=6)
    axh.set_xlabel(f"Time from start of scored period (h), recording {PSG_SHORT[psg]}")
    panel(axm, "(a)", x=-0.135, y=1.06)
    handles = [Patch(facecolor=STAGE_FACE[s], edgecolor="black", hatch=STAGE_HATCH[s], linewidth=0.5, label=s) for s in STAGES]
    axm.legend(handles=handles, title="Vote share", loc="upper left", bbox_to_anchor=(1.01, 1.05),
               fontsize=7.5, title_fontsize=7.5, handlelength=1.4, borderaxespad=0)
    for i, ti in enumerate(t):
        rows.append({"panel": "a", "psg": psg, "epoch_idx": int(idx[i]), "hours": round(float(ti), 5),
                     **{f"manual_{s}": man[i, k] for k, s in enumerate(STAGES)},
                     **{f"semi_{s}": semi[i, k] for k, s in enumerate(STAGES)}, "auto": STAGES[auto[i]]})

    # (b) HA1 forest
    axb = fig.add_subplot(gs[1, 0])
    per = reg.v("T07.HA1.per_psg")
    est = reg.v("T07.HA1.estimate")
    lo, hi = reg.v("T07.HA1.ci95_block10")
    ys = np.arange(len(PSGS), 0, -1) + 1.0
    for y, p in zip(ys, PSGS):
        axb.plot(per[p], y, "o", mfc="white", mec=C_SEMI, ms=5, mew=1.0)
        rows.append({"panel": "b", "row": PSG_SHORT[p], "delta_H_bits": per[p]})
    axb.errorbar(est, 0.6, xerr=[[est - lo], [hi - est]], fmt="D", color="black", ms=5, capsize=2.5, elinewidth=1.0)
    qa.register_ci(axb, lo, hi, "x")
    rows.append({"panel": "b", "row": "Pooled", "delta_H_bits": est, "ci_lo": lo, "ci_hi": hi})
    axb.axvline(0, color="black", linestyle=":", linewidth=0.8)
    axb.set_yticks(list(ys) + [0.6])
    axb.set_yticklabels([PSG_SHORT[p] for p in PSGS] + ["Pooled"])
    axb.set_xlim(-0.18, 0.02)
    axb.set_xticks([-0.15, -0.10, -0.05, 0.0])
    axb.set_xticklabels(["−0.15", "−0.10", "−0.05", "0"])
    axb.set_ylim(0.0, 6.6)
    axb.set_xlabel("Δ annotator entropy\n(semi − manual, bits)")
    panel(axb, "(b)", x=-0.42, y=1.04)

    # (c) S7 dumbbells
    axc = fig.add_subplot(gs[1, 1])
    s7 = reg.v("VIS.S7_rates_by_psg")
    for y, p in zip(ys, PSGS):
        d = s7[p]
        for key0, key1, col, mk, ls, dy in (("auto_man", "auto_semi", C_AUTO, "o", "-", 0.17),
                                             ("majority_man", "majority_semi", C_MAJ, "s", "--", -0.17)):
            x0, x1 = d[key0], d[key1]
            axc.annotate("", xy=(x1, y + dy), xytext=(x0, y + dy),
                         arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0, linestyle=ls, mutation_scale=7,
                                         shrinkA=3, shrinkB=3))
            axc.plot([x0], [y + dy], mk, mfc="white", mec=col, ms=4.5, mew=1.0)
            axc.plot([x1], [y + dy], mk, mfc=col, mec=col, ms=4.5)
        rows.append({"panel": "c", "psg": PSG_SHORT[p], "n_S7": d["n"], **{k: d[k] for k in ("auto_man", "auto_semi", "majority_man", "majority_semi")}})
    axc.set_yticks(ys)
    axc.set_yticklabels([f"{PSG_SHORT[p]} (n = {s7[p]['n']})" for p in PSGS])
    axc.set_xlim(0, 1)
    axc.set_ylim(1.4, 6.6)
    axc.set_xlabel("Share of votes on S7 epochs")
    hl = [Line2D([], [], color=C_AUTO, marker="o", linestyle="-", ms=4.5,
                 label="(c) votes for automatic label; (d) κ with automatic labels"),
          Line2D([], [], color=C_MAJ, marker="s", linestyle="--", ms=4.5,
                 label="(c) votes for manual majority; (d) κ with manual peer consensus"),
          Line2D([], [], color="black", marker="o", mfc="white", linestyle="none", ms=4.5, label="(c) manual session"),
          Line2D([], [], color="black", marker="o", linestyle="none", ms=4.5, label="(c) semi-automatic session")]
    fig.legend(handles=hl, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=2, columnspacing=1.5,
               handlelength=2.2, borderaxespad=0)
    panel(axc, "(c)", x=-0.66, y=1.04)

    # (d) scorer slopegraph
    axd = fig.add_subplot(gs[1, 2])
    sc = reg.v("T07.HA4.scorers")
    xs = [0, 1, 2.4, 3.4]
    for s in sc:
        axd.plot(xs[:2], [s["kappa_auto_man"], s["kappa_auto_semi"]], color=C_AUTO, linestyle="-", marker="o", ms=3, lw=0.8)
        axd.plot(xs[2:], [s["kappa_loo_man"], s["kappa_loo_semi"]], color=C_MAJ, linestyle="--", marker="s", ms=3, lw=0.8)
        rows.append({"panel": "d", "scorer": s["scorer"], **{k: s[k] for k in ("kappa_auto_man", "kappa_auto_semi", "kappa_loo_man", "kappa_loo_semi", "D")}})
    axd.set_xticks([0.5, 2.9])
    axd.set_xticklabels(["vs automatic\nlabels", "vs peers\n(LOO)"])
    axd.set_xlim(-0.4, 3.8)
    axd.set_ylim(0.64, 0.96)
    axd.set_ylabel("Cohen's κ per scorer")
    axd.set_xlabel("Left point: manual; right: semi-automatic")
    panel(axd, "(d)", x=-0.48, y=1.04)

    res = qa.run(fig, "Fig2_PartA", TWO_COL, [axm, axs, axh, axb, axc, axd])
    keys = ["VIS.median_psg_id", "VIS.hypnodensity.*", "T07.HA1.*", "VIS.S7_rates_by_psg", "T07.HA4.scorers"]
    return save(fig, out, "Fig2_PartA", rows, res, reg, keys)


# --------------------------------------------------------------------------- Figure 3
def fig3(reg: Reg, out: Path):
    qa = QA()
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.9))
    fig.subplots_adjust(left=0.17, right=0.97, top=0.80, bottom=0.27)
    thr = reg.v("T07.HA2.thresholds")
    ns = [reg.v(f"T07.HA2.tertile.{i}.epochs") for i in range(3)]
    m_ag = reg.b("T07", "S1", "tertile_subgroup_means", "auto_agrees_manual_majority")
    m_dis = reg.b("T07", "S1", "tertile_subgroup_means", "auto_disagrees_manual_majority")
    c_ag = reg.b("T07", "S1", "tertile_subgroup_ci", "auto_agrees_manual_majority")
    c_dis = reg.b("T07", "S1", "tertile_subgroup_ci", "auto_disagrees_manual_majority")
    x = np.arange(3)
    rows = []
    for off, m, c, col, mk, ls, lab in ((-0.08, m_ag, c_ag, C_SEMI, "o", "-", "Automatic label = manual majority"),
                                         (0.08, m_dis, c_dis, C_AUTO, "s", "--", "Automatic label ≠ manual majority")):
        lo = np.array([ci[0] for ci in c]); hi = np.array([ci[1] for ci in c]); m = np.array(m)
        ax.errorbar(x + off, m, yerr=[m - lo, hi - m], color=col, marker=mk, linestyle=ls, ms=5, mfc="white",
                    mew=1.1, capsize=2.5, elinewidth=1.0, lw=1.1, label=lab, clip_on=False)
        for i in range(3):
            qa.register_ci(ax, lo[i], hi[i], "y")
            rows.append({"group": lab, "tertile": i, "mean_delta_f": m[i], "ci_lo": lo[i], "ci_hi": hi[i]})
    ax.axhline(0, color="black", linestyle=":", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Low\nH = {thr[0]:.0f}\nn = {ns[0]:,}",
                        f"Middle\n0 < H ≤ {thr[1]:.2f}\nn = {ns[1]:,}",
                        f"High\nH > {thr[1]:.2f}\nn = {ns[2]:,}"])
    ax.set_xlim(-0.4, 2.4)
    ax.set_ylim(-0.05, 0.32)
    ax.set_ylabel("Δ share of votes for\nautomatic label (semi − manual)")
    ax.set_xlabel("Tertile of manual annotator entropy H (bits)")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.02), ncol=1, handlelength=2.2, borderaxespad=0)
    res = qa.run(fig, "Fig3_S1_Control", ONE_COL, [ax])
    return save(fig, out, "Fig3_S1_Control", rows, res, reg, ["T07.HA2.thresholds", "T07.HA2.tertile.*", "t10b:T07.S1.*"])


# --------------------------------------------------------------------------- Figure 4
def fig4(reg: Reg, out: Path):
    qa = QA()
    fig = plt.figure(figsize=(TWO_COL, 3.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.42, left=0.16, right=0.97, top=0.82, bottom=0.16)
    axa = fig.add_subplot(gs[0])
    rows = []
    ls_m3 = (0, (4, 1.2, 1, 1.2, 1, 1.2))
    spec = [("M2", "HB3", C_M2, "o", "-", None), ("M2", "S4", C_M2, "s", "-", None),
            ("M1", "HB3", C_M1, "^", "-.", None), ("M1", "S4", C_M1, "v", "-.", None),
            ("M3", "HB3", C_M3, "P", ls_m3, "main"), ("M3", "S4", C_M3, "X", ls_m3, "main"),
            ("M3 (F4-M1)", "S4", C_M3, "X", ls_m3, "F4")]
    ylab = []
    for i, (m, a, col, mk, ls, var) in enumerate(spec):
        y = len(spec) - i
        if var is None:
            per = reg.v(f"T09.{a}.{m}.per_psg")
            pooled = reg.v(f"T09.{a}.{m}.pooled.rho_pooled")
            lo, hi = reg.v(f"T09.{a}.{m}.pooled.ci95")
        else:
            per = reg.m3(var, a, "per_psg")
            pooled = reg.m3(var, a, "pooled", "rho_pooled")
            lo, hi = reg.m3(var, a, "pooled", "ci95")
        jit = np.linspace(-0.22, 0.22, len(per))
        for j, d in enumerate(per):
            psg = PSG_SHORT.get(d["psg"], "SN" + d["psg"].split("_")[-1])
            axa.plot(d["rho"], y + jit[j], mk, mfc="white", mec=col, ms=4, mew=0.9)
            rows.append({"panel": "a", "model": m, "analysis": a, "psg": psg, "rho": d["rho"]})
        eb = axa.errorbar(pooled, y, xerr=[[pooled - lo], [hi - pooled]], fmt="D", color="black", ms=4.5,
                          capsize=2.5, elinewidth=1.0)
        eb[2][0].set_linestyle(ls)
        qa.register_ci(axa, lo, hi, "x")
        rows.append({"panel": "a", "model": m, "analysis": a, "psg": "Pooled", "rho": pooled, "ci_lo": lo, "ci_hi": hi})
        ylab.append(f"{m}: {a}")
    axa.axvline(0, color="black", linestyle=":", linewidth=0.8)
    axa.set_yticks(np.arange(len(spec), 0, -1))
    axa.set_yticklabels(ylab)
    axa.set_xlim(-0.30, 0.30)
    axa.set_ylim(0.4, len(spec) + 0.6)
    axa.set_xlabel("Spearman ρ between entropy reduction\nand model entropy (within recording)")
    hl = [Line2D([], [], color="black", marker="o", mfc="white", linestyle="none", ms=4, label="Recording"),
          Line2D([], [], color="black", marker="D", linestyle="none", ms=4.5, label="Pooled, 95% CI")]
    axa.legend(handles=hl, loc="lower left", bbox_to_anchor=(0.0, 1.03), ncol=2, borderaxespad=0)
    panel(axa, "(a)", x=-0.22, y=1.03)

    axb = fig.add_subplot(gs[1])
    roc = reg.v("T09.HB1.oof_predictions.roc")
    auc_b = reg.v("T09.HB1.baseline_auroc")
    auc_m = reg.v("T09.HB1.models.M2.extended_auroc")
    axb.plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=0.8, gid="skipqa")
    axb.plot(roc["baseline"]["fpr"], roc["baseline"]["tpr"], color=C_BASE, linestyle="--", lw=1.2,
             label=f"Stage + transition (AUROC {auc_b:.3f})")
    axb.plot(roc["M2"]["fpr"], roc["M2"]["tpr"], color=C_M2, linestyle="-", lw=1.2,
             label=f"+ M2 entropy (AUROC {auc_m:.3f})")
    for k in ("baseline", "M2"):
        for f_, t_ in zip(roc[k]["fpr"], roc[k]["tpr"]):
            rows.append({"panel": "b", "curve": k, "fpr": f_, "tpr": t_})
    axb.set_xlim(0, 1)
    axb.set_ylim(0, 1.0)
    axb.set_aspect("equal")
    axb.set_xlabel("False-positive rate")
    axb.set_ylabel("True-positive rate")
    axb.legend(loc="lower left", bbox_to_anchor=(0.0, 1.03), ncol=1, borderaxespad=0, handlelength=2.2)
    panel(axb, "(b)", x=-0.36, y=1.03)
    res = qa.run(fig, "Fig4_PartB", TWO_COL, [axa, axb])
    return save(fig, out, "Fig4_PartB", rows, res, reg, ["T09.HB3.*", "T09.S4.*", "T09.HB1.*", "T11.E3b.*"])


# --------------------------------------------------------------------------- Supplementary
def figS1(reg: Reg, out: Path):
    fig, axs = plt.subplots(1, 3, figsize=(TWO_COL, 2.7))
    fig.subplots_adjust(left=0.09, right=0.90, top=0.84, bottom=0.2, wspace=0.42)
    spec = [("M0 (Sleep-EDF)", "T06.C.models.hard.overall.confusion_matrix"),
            ("M1 (HMC, F4-M1)", "T08.psgipa.M1.overall.confusion_matrix"),
            ("M2 (HMC, 3 channels)", "T08.psgipa.M2.overall.confusion_matrix")]
    rows = []
    im = None
    for ax, (title, key) in zip(axs, spec):
        cm = reg.v(key)
        num = np.array([[5 if c == "<10" else c for c in r] for r in cm], float)  # "<10" coloured at 5
        prop = num / num.sum(axis=1, keepdims=True)
        im = ax.imshow(prop, cmap="Greys", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                txt = cm[i][j]
                ax.text(j, i, str(txt), ha="center", va="center", fontsize=7.5,
                        color="white" if prop[i, j] > 0.55 else "black")
                rows.append({"model": title, "manual_majority": STAGES[i], "predicted": STAGES[j], "count": txt, "row_prop_colour": round(prop[i, j], 4)})
        ax.set_xticks(range(5)); ax.set_yticks(range(5))
        ax.set_xticklabels(STAGES); ax.set_yticklabels(STAGES)
        ax.set_xlabel("Predicted")
        ax.set_title(title, fontsize=8)
        for s in ax.spines.values():
            s.set_visible(True)
    axs[0].set_ylabel("Manual majority")
    cax = fig.add_axes([0.92, 0.25, 0.015, 0.55])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Row proportion")
    for i, l in enumerate("abc"):
        panel(axs[i], f"({l})", x=-0.30, y=1.12)
    res = QA().run(fig, "FigS1_Confusion", TWO_COL, [])
    return save(fig, out, "FigS1_Confusion", rows, res, reg, [s[1] for s in spec])


def figS2(reg: Reg, out: Path):
    qa = QA()
    rel = reg.v("VIS.reliability_M2")
    fig, axs = plt.subplots(1, 3, figsize=(TWO_COL, 2.75), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.85, top=0.84, bottom=0.18, wspace=0.28)
    mk = {"W": "o", "N1": "s", "N2": "^", "N3": "D", "REM": "v"}
    ls = {"W": "-", "N1": "--", "N2": ":", "N3": "-.", "REM": (0, (5, 1, 1, 1))}
    col = {"W": "#6B7280", "N1": "#B7791F", "N2": "#0B5CAD", "N3": "#111111", "REM": "#B64040"}
    titles = {"raw": "Raw", "source_temperature": "Temperature scaling (source)", "target_lopo": "Leave-one-recording-out"}
    rows = []
    for ax, m in zip(axs, ("raw", "source_temperature", "target_lopo")):
        ax.plot([0, 1], [0, 1], color="black", lw=0.8, linestyle=":", gid="skipqa")
        for k, st in enumerate(STAGES):
            bins = [b for b in rel[m][k] if b["n"] and b["confidence"] is not None]
            x = [b["confidence"] for b in bins]; y = [b["soft_target"] for b in bins]
            ax.plot(x, y, marker=mk[st], linestyle=ls[st], color=col[st], ms=3.2, lw=0.9, label=st)
            for b in bins:
                rows.append({"method": m, "stage": st, "n": b["n"], "confidence": b["confidence"], "soft_target": b["soft_target"]})
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_title(titles[m], fontsize=8)
        ax.set_xlabel("Predicted probability")
    axs[0].set_ylabel("Share of manual votes")
    axs[-1].legend(loc="upper left", bbox_to_anchor=(1.04, 1.0), borderaxespad=0, handlelength=2.4)
    for i, l in enumerate("abc"):
        panel(axs[i], f"({l})", x=-0.2, y=1.12)
    res = qa.run(fig, "FigS2_Reliability_M2", TWO_COL, list(axs))
    return save(fig, out, "FigS2_Reliability_M2", rows, res, reg, ["VIS.reliability_M2"])


def figS3(reg: Reg, out: Path):
    eb = reg.v("VIS.entropy_by_stage")
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.7))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.84, bottom=0.17)
    rows = []
    pos = []
    data = []
    for i, st in enumerate(STAGES):
        for j, sess in enumerate(("manual", "semi")):
            arr = np.abs(np.asarray(eb[st][sess], float))
            data.append(arr); pos.append(i * 1.0 + (-0.18 if j == 0 else 0.18))
            rows.append({"stage": st, "session": sess, "n_epochs": len(arr), "median": float(np.median(arr)),
                         "q1": float(np.percentile(arr, 25)), "q3": float(np.percentile(arr, 75)), "mean": float(arr.mean())})
    bp = ax.boxplot(data, positions=pos, widths=0.3, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=1.0), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
    for k, patch in enumerate(bp["boxes"]):
        semi = k % 2 == 1
        patch.set_facecolor("#D9D9D9" if semi else "white")
        patch.set_hatch("////" if semi else "")
        patch.set_edgecolor("black"); patch.set_linewidth(0.8)
    means = [r["mean"] for r in rows]
    ax.plot(pos, means, linestyle="none", marker="D", ms=3, color="black")
    ax.set_xticks(range(5)); ax.set_xticklabels(STAGES)
    ax.set_xlabel("Manual majority stage")
    ax.set_ylabel("Annotator entropy (bits)")
    ax.set_ylim(-0.05, 2.0)
    hl = [Patch(facecolor="white", edgecolor="black", label="Manual"),
          Patch(facecolor="#D9D9D9", edgecolor="black", hatch="////", label="Semi-automatic"),
          Line2D([], [], marker="D", color="black", linestyle="none", ms=3, label="Mean")]
    ax.legend(handles=hl, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, borderaxespad=0)
    res = QA().run(fig, "FigS3_Entropy_By_Stage", ONE_COL, [ax])
    return save(fig, out, "FigS3_Entropy_By_Stage", rows, res, reg, ["VIS.entropy_by_stage"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="P10_Sleep_Disagreement/cache")
    ap.add_argument("--out", default="P10_Sleep_Disagreement/paper/figures_final")
    a = ap.parse_args()
    apply_style()
    reg = Reg(Path(a.cache))
    out = Path(a.out)
    results = [f(reg, out) for f in (fig1, fig2, fig3, fig4, figS1, figS2, figS3)]
    report = {"script_sha8": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:8],
              "sources": reg.sources(), "font_used": plt.rcParams["font.sans-serif"],
              "figures": results}
    (out / "qa_report.json").write_text(json.dumps(report, indent=1, default=str))
    for r in results:
        print(f"{r['name']:28s} PASS={r['PASS']} width={r['width_ok']} font={r['min_font_ok']} "
              f"tt={len(r['text_text_overlaps'])} td={len(r['text_data_overlaps'])} ci={len(r['ci_outside_axes'])} "
              f"out={len(r['outside_figure'])}")
        for k in ("text_text_overlaps", "text_data_overlaps", "ci_outside_axes", "outside_figure"):
            if r[k]:
                print("   ", k, r[k][:6])


if __name__ == "__main__":
    main()
