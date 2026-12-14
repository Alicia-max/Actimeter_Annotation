#!/usr/bin/env python
"""Export the video-only 6-class TR labels used by the one-vs-rest decoder.

Does not train a classifier and does not load BOLD. Events + realignment parameters only.
"""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

import decoder as dec
import scans as sc

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = Path("/home/users/m/milloz/bids_etude/derivatives/linear_decoder/video_labels/6class_delay4_noFD")


def parse_args():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default=str(HERE / "config.json"))
    parser.add_argument("--experiment", type=str, default="6class_delay4_C0p1")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUT))
    return parser.parse_args()


def export_subject(subject, config, spec, out_dir):
    subject = dec.normalize_subject(subject)
    tr = float(config["tr"])
    delay = float(spec["hrf_delay"])
    categories = list(spec["categories"])
    fd_threshold = dec.fd_threshold_for(config)
    rows = []
    event_rows = []
    event_id = 1
    for scan in sc.video_scans(config, subject):
        run = scan.run
        problems = sc.scan_problems(scan, need_events=True, need_mask=False)
        if problems:
            raise FileNotFoundError(f"sub-{subject} {scan.name}: " + "; ".join(problems))
        events = pd.read_csv(scan.events_path, sep="\t")
        motion = sc.load_motion(scan.motion_path)
        n_volumes = len(motion)
        fd = sc.framewise_displacement(motion)
        good_motion = fd < fd_threshold
        vol_labels, category_mask, hotel_groups, event_records = dec.create_shifted_labels_and_hotel_groups(
            events=events,
            n_volumes=n_volumes,
            tr=tr,
            delay=delay,
            category_col="trial_type",
            hotel_col="hotel_id",
            label_mode=spec["internal_label_mode"],
            categories=categories,
            qst_2_category=config["qst_2_category"],
        )
        vol_labels = np.asarray(vol_labels)
        category_mask = np.asarray(category_mask, dtype=bool)
        hotel_groups = np.asarray(hotel_groups)
        kept = category_mask & good_motion
        for tr_idx in range(n_volumes):
            rows.append({
                "subject": subject,
                "run": int(run),
                "TR": int(tr_idx),
                "time": float(tr_idx) * tr,
                "label": str(vol_labels[tr_idx]),
                "hotel_id": int(hotel_groups[tr_idx]),
                "kept": bool(kept[tr_idx]),
            })
        for record in event_records:
            idx = np.asarray(record["tr_indices"], dtype=int)
            event_rows.append({
                "subject": subject,
                "run": int(run),
                "event_id": event_id,
                "hotel_id": int(record["hotel_id"]),
                "label": str(record["label"]),
                "n_TRs": int(len(idx)),
                "first_TR": int(idx[0]) if len(idx) else -1,
                "last_TR": int(idx[-1]) if len(idx) else -1,
            })
            event_id += 1
        print(f"  sub-{subject} run-{run}: {int(kept.sum())}/{n_volumes} TRs kept")
    tr_df = pd.DataFrame(rows)
    ev_df = pd.DataFrame(event_rows)
    tr_df.to_csv(out_dir / f"sub-{subject}_video_tr_labels.csv", index=False)
    ev_df.to_csv(out_dir / f"sub-{subject}_video_event_labels.csv", index=False)
    counts = tr_df.loc[tr_df["kept"], "label"].value_counts().to_dict()
    print(f"sub-{subject}: kept {counts}")
    return tr_df


def main():
    args = parse_args()
    spec = dec.lookup_experiment(args.experiment)
    spec = dec.validate_experiment(
        spec["n_classes"], spec["label_mode"], spec["hrf_delay"],
        svc_c=spec.get("svc_c"), estimator=spec.get("estimator", "svc"),
    )
    config = dec.load_config(dec.resolve_path(args.config))
    config.setdefault("roi", "cortical")  # only needed to build (unused) mask paths
    config["fd_censoring"] = False
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"experiment : {spec['name']}")
    print(f"label_mode : {spec['label_mode']} ({spec['internal_label_mode']})")
    print(f"categories : {spec['categories']}")
    print(f"no-task    : rest of {dec.NO_TASK_DURATION_S:g} s")
    print(f"delay      : {spec['hrf_delay']} s   FD off")
    print(f"output     : {out_dir}", flush=True)
    subjects = sorted(config["runs_video"], key=lambda s: int(s) if str(s).isdigit() else s)
    for subject in subjects:
        export_subject(subject, config, spec, out_dir)
    (out_dir / "README.txt").write_text(
        "Video-only labelling used by the 6-class one-vs-rest decoder "
        "(delayed boxcar, no FD, rest as no-task).\n\n"
        "label_mode: video / simple_labelling (clip viewing only; questions excluded).\n"
        "HRF delay: 4 s.\n"
        "Categories: map, landscape, sport, face, room, no-task.\n"
        "no-task = trial_type 'rest' of 10 s (rest events of other durations are unlabeled).\n"
        "fixation_cross, memory questions, feedback and emotional questions are unlabeled (exclude).\n"
        "kept=True rows are the TRs actually used to train the OVR (noFD: labelled TRs).\n"
        "Unlabelled TRs have label='exclude' and kept=False. hotel_id=-1 if unlabeled.\n"
    )
    print(f"Wrote {len(subjects)} subjects to {out_dir}")


if __name__ == "__main__":
    main()
