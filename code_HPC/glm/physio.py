#!/usr/bin/env python
"""Cardiac RETROICOR regressors from the Siemens pulse (PPG) recordings.

Input (BIDS, next to the BOLD)
    <dataset_root>/sub-XX/ses-YY/func/<scan>_recording-cardiac_physio.tsv.gz   500 Hz
    columns PPG100C (pulse) and MRTtrigger (5 V, 20 ms, one pulse at the start of every volume)

Steps
    1. Volume times come from the MRTtrigger pulses (one per volume, the first at t = 0),
       so the alignment with the BOLD does not rely on the nominal TR.
    2. PPG: zero-phase band-pass 0.5-4 Hz, local amplitude normalisation, peak detection
       (minimum spacing from the dominant heart-rate period).
    3. Beat correction: a peak that makes an inter-beat interval < 0.55 x local median is
       dropped (the weaker one), a gap > 1.6 x local median gets the missing beats inserted.
    4. Cardiac phase of every volume (Glover et al., 2000): phase = 2*pi*(t - t_prev_beat) /
       (t_next_beat - t_prev_beat); regressors sin(m*phase), cos(m*phase), m = 1..order
       (order 3 -> 6 regressors named card_sin1, card_cos1, ...).

The phase is evaluated at the volume onset, which is the reference of the slice-timing
correction (first slice), the same time base as the GLM design matrix (frame_times = i * TR).
No respiration recording exists, so only cardiac terms are produced.

Standalone use (writes the regressors and a QC figure for every available scan):
    python physio.py --subjects 06 07 --task video
    python physio.py --all
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

HR_RANGE_BPM = (45.0, 110.0)
MAX_CORRECTED_FRACTION = 0.05
MAX_MISSING_VOLUMES = 5  # tolerated number of final volumes beyond the end of the recording


class PhysioError(Exception):
    pass


# ---------------------------------------------------------------------------- reading
def recording_path(config, scan):
    func = Path(config["dataset_root"]) / f"sub-{scan.subject}" / f"ses-{scan.session}" / "func"
    return func / f"{scan.name}_recording-cardiac_physio.tsv.gz"


def load_recording(path):
    """PPG, trigger, sampling frequency (Hz) and start time (s) of one recording."""
    path = Path(path)
    if not path.exists():
        raise PhysioError(f"physio recording not found: {path.name}")
    with open(path.with_name(path.name.replace(".tsv.gz", ".json"))) as handle:
        meta = json.load(handle)
    columns = meta["Columns"]
    table = pd.read_csv(path)  # the .tsv.gz of this dataset is comma-separated with a header line
    if "PPG100C" not in table.columns or "MRTtrigger" not in table.columns:
        table = pd.read_csv(path, sep="\t", header=None, names=columns)
    if "PPG100C" not in table.columns or "MRTtrigger" not in table.columns:
        raise PhysioError(f"{path.name}: columns {list(table.columns)} do not contain PPG100C / MRTtrigger")
    return (table["PPG100C"].to_numpy(float), table["MRTtrigger"].to_numpy(float),
            float(meta["SamplingFrequency"]), float(meta.get("StartTime", 0.0)))


def volume_times(trigger, fs, start, n_volumes):
    """Onset time (s) of every volume from the MRTtrigger pulses."""
    high = trigger > 0.5 * np.nanmax(trigger)
    rising = np.flatnonzero(high[1:] & ~high[:-1]) + 1
    if high[0]:
        rising = np.concatenate([[0], rising])
    times = rising / fs + start
    missing = n_volumes - len(times)
    if missing > MAX_MISSING_VOLUMES:
        raise PhysioError(f"{len(times)} trigger pulses for {n_volumes} volumes")
    if missing > 0:  # the recording stopped a few volumes early: those volumes get no phase (NaN)
        return np.concatenate([times, np.full(missing, np.nan)]), int(len(times))
    return times[:n_volumes], int(len(times))


# ------------------------------------------------------------------------------ beats
def detect_beats(ppg, fs, low=0.5, high=4.0):
    """Beat times (s) of a PPG signal, with correction counts."""
    from scipy.signal import butter, find_peaks, sosfiltfilt, welch

    x = np.asarray(ppg, float)
    x = np.nan_to_num(x - np.nanmedian(x))
    y = sosfiltfilt(butter(2, [low, high], btype="band", fs=fs, output="sos"), x)
    window = int(10 * fs)
    envelope = pd.Series(y).rolling(window, center=True, min_periods=window // 4).std().to_numpy()
    envelope = np.maximum(envelope, 1e-3 * np.nanmax(envelope))
    yn = y / envelope

    freqs, power = welch(yn, fs=fs, nperseg=int(min(len(yn), 20 * fs)))
    band = (freqs >= 0.7) & (freqs <= 2.5)
    period = 1.0 / freqs[band][np.argmax(power[band])]
    peaks, props = find_peaks(yn, distance=max(1, int(0.6 * period * fs)), prominence=0.5)
    if len(peaks) < 10:
        raise PhysioError("fewer than 10 pulse peaks detected")
    beats = peaks / fs
    prominence = props["prominences"]

    # 1. drop the weaker of two peaks closer than 0.55 x local interval
    kept, kept_prom, removed = [beats[0]], [prominence[0]], 0
    recent = []
    for time, prom in zip(beats[1:], prominence[1:]):
        local = np.median(recent[-10:]) if recent else period
        interval = time - kept[-1]
        if interval < 0.55 * local:
            removed += 1
            if prom > kept_prom[-1]:
                kept[-1], kept_prom[-1] = time, prom
            continue
        recent.append(interval)
        kept.append(time)
        kept_prom.append(prom)
    beats = np.asarray(kept)

    # 2. insert beats in gaps longer than 1.6 x local interval
    intervals = np.diff(beats)
    local = pd.Series(intervals).rolling(11, center=True, min_periods=1).median().to_numpy()
    filled, inserted = [beats[0]], 0
    for index, interval in enumerate(intervals):
        if interval > 1.6 * local[index]:
            count = int(round(interval / local[index]))
            for step in range(1, count):
                filled.append(beats[index] + step * interval / count)
                inserted += 1
        filled.append(beats[index + 1])
    beats = np.asarray(filled)
    return beats, {"n_peaks": int(len(peaks)), "n_removed": int(removed), "n_inserted": int(inserted),
                   "dominant_period_s": float(period)}


def cardiac_phase(times, beats):
    """Cardiac phase (0..2*pi) at ``times``; beats beyond the recording are extrapolated with the median interval."""
    beats = np.asarray(beats, float)
    median_ibi = float(np.median(np.diff(beats)))
    extended = np.concatenate([[beats[0] - median_ibi], beats, [beats[-1] + median_ibi]])
    index = np.clip(np.searchsorted(extended, times, side="right") - 1, 0, len(extended) - 2)
    previous, following = extended[index], extended[index + 1]
    return 2 * np.pi * (times - previous) / (following - previous)


def retroicor_table(phase, order):
    columns = {}
    for m in range(1, int(order) + 1):
        columns[f"card_sin{m}"] = np.sin(m * phase)
        columns[f"card_cos{m}"] = np.cos(m * phase)
    return pd.DataFrame(columns)


# ------------------------------------------------------------------------------ driver
def cardiac_regressors(path, n_volumes, order=3):
    """Regressors (one row per volume), QC dict, beat times, volume times, filtered-signal inputs."""
    ppg, trigger, fs, start = load_recording(path)
    times, n_triggers = volume_times(trigger, fs, start, n_volumes)
    beats, info = detect_beats(ppg, fs)
    phase = cardiac_phase(times, beats)
    table = retroicor_table(phase, order).fillna(0.0)  # volumes without physio -> 0
    n_missing = int(np.isnan(times).sum())

    ibi = np.diff(beats)
    hr = 60.0 / np.median(ibi)
    corrected = (info["n_removed"] + info["n_inserted"]) / max(len(beats), 1)
    flags = []
    if not HR_RANGE_BPM[0] <= hr <= HR_RANGE_BPM[1]:
        flags.append(f"median HR {hr:.0f} bpm outside {HR_RANGE_BPM}")
    if corrected > MAX_CORRECTED_FRACTION:
        flags.append(f"{100 * corrected:.1f}% of beats corrected")
    if n_missing:
        flags.append(f"last {n_missing} volume(s) beyond the end of the recording (regressors set to 0)")
    elif n_triggers - n_volumes not in (0, 1):  # one trailing trigger after the last volume is normal here
        flags.append(f"{n_triggers} triggers for {n_volumes} volumes")
    qc = {
        "recording_s": round(len(ppg) / fs, 1), "n_volumes": int(n_volumes), "n_triggers": n_triggers,
        "n_beats": int(len(beats)), "median_hr_bpm": round(float(hr), 1),
        "sd_ibi_s": round(float(np.std(ibi)), 3), "min_ibi_s": round(float(ibi.min()), 3),
        "max_ibi_s": round(float(ibi.max()), 3), **info,
        "corrected_fraction": round(float(corrected), 4),
        "flag": "; ".join(flags) if flags else "ok",
    }
    return table, qc, beats, times, (ppg, fs, start)


def plot_qc(path, ppg, fs, start, beats, times, table, qc, title):
    import matplotlib.pyplot as plt

    time = start + np.arange(len(ppg)) / fs
    fig, axes = plt.subplots(3, 1, figsize=(11, 8))
    zoom = (time >= start + 30) & (time < start + 60)
    axes[0].plot(time[zoom], ppg[zoom], lw=0.8)
    inside = beats[(beats >= time[zoom][0]) & (beats <= time[zoom][-1])]
    axes[0].plot(inside, np.interp(inside, time, ppg), "rv", ms=5)
    axes[0].set_title(f"{title}: PPG with detected beats (30 s excerpt)")
    axes[1].plot(beats[1:], 60.0 / np.diff(beats), lw=0.8)
    axes[1].set_ylabel("heart rate (bpm)")
    axes[1].set_xlabel("time (s)")
    axes[1].set_title(f"median {qc['median_hr_bpm']} bpm, {qc['n_beats']} beats, "
                      f"removed {qc['n_removed']} / inserted {qc['n_inserted']}  ->  {qc['flag']}")
    axes[2].plot(times, table["card_sin1"], lw=0.8, label="card_sin1")
    axes[2].plot(times, table["card_cos1"], lw=0.8, label="card_cos1")
    axes[2].set_xlabel("volume onset (s)")
    axes[2].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def process_scan(config, scan, n_volumes, order, out_dir, figure=True):
    """Write <scan>_desc-cardiac_regressors.tsv, _beats.tsv and a QC figure; return (table, qc)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table, qc, beats, times, (ppg, fs, start) = cardiac_regressors(recording_path(config, scan), n_volumes, order)
    table.to_csv(out_dir / f"{scan.name}_desc-cardiac_regressors.tsv", sep="\t", index=False)
    pd.DataFrame({"beat_time_s": beats}).to_csv(out_dir / f"{scan.name}_desc-cardiac_beats.tsv", sep="\t", index=False)
    if figure:
        plot_qc(out_dir / f"{scan.name}_desc-cardiac_qc.png", ppg, fs, start, beats, times, table, qc, scan.name)
    return table, qc


def physio_dir(config):
    return Path(config.get("physio", {}).get(
        "output_dir", "/home/users/m/milloz/bids_etude/derivatives/physio_regressors"))


def main():
    import nibabel as nib

    sys.path.insert(0, str(HERE))
    import glm_native as g

    parser = argparse.ArgumentParser(description="Cardiac RETROICOR regressors + QC for every available scan")
    parser.add_argument("--config", default=str(HERE / "config_glm_native.json"))
    parser.add_argument("--subjects", nargs="*", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--task", default="video")
    parser.add_argument("--order", type=int, default=None)
    args = parser.parse_args()

    config = g.load_config(args.config)
    order = args.order or config.get("physio", {}).get("cardiac_order", 3)
    subjects = args.subjects or (sorted(config["runs_video"]) if args.all else None)
    if not subjects:
        parser.error("give --subjects ... or --all")

    rows = []
    for subject in subjects:
        for scan in g.scans_for(config, subject, args.task):
            row = {"subject": subject, "scan": scan.name}
            try:
                n_volumes = int(nib.load(str(scan.bold_path)).shape[-1])
                _, qc = process_scan(config, scan, n_volumes, order, physio_dir(config) / f"sub-{subject}")
                row.update(qc)
            except PhysioError as error:
                row["flag"] = f"NO PHYSIO: {error}"
            except Exception as error:  # keep going, report the scan
                row["flag"] = f"ERROR: {type(error).__name__}: {error}"
            rows.append(row)
            print(f"{scan.name}: {row.get('median_hr_bpm', '')} bpm  {row['flag']}", flush=True)
    summary = pd.DataFrame(rows)
    out = physio_dir(config) / f"physio_qc_{args.task}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)
    print(f"QC table: {out}")


if __name__ == "__main__":
    main()
