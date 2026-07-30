#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert SC-PGO pose files to TUM trajectory format.

Uses:
  - odom_poses.txt / optimized_poses.txt  (KITTI 3x4: r00 r01 r02 tx ...)
  - times.txt                             (one timestamp per keyframe)

Output TUM per line:
  timestamp tx ty tz qx qy qz qw

Examples:
  python3 scpgo_results_to_tum.py
  python3 scpgo_results_to_tum.py --results-dir /path/to/SC-PGO/Results
  python3 scpgo_results_to_tum.py --poses odom_poses.txt --output tum/scpgo_odom.tum
"""

from __future__ import print_function

import argparse
import os
import sys


def rot_to_quat(R):
    """3x3 rotation matrix -> (qx, qy, qz, qw)."""
    r00, r01, r02 = R[0]
    r10, r11, r12 = R[1]
    r20, r21, r22 = R[2]
    tr = r00 + r11 + r22
    if tr > 0.0:
        s = (tr + 1.0) ** 0.5 * 2.0
        qw = 0.25 * s
        qx = (r21 - r12) / s
        qy = (r02 - r20) / s
        qz = (r10 - r01) / s
    elif (r00 > r11) and (r00 > r22):
        s = (1.0 + r00 - r11 - r22) ** 0.5 * 2.0
        qw = (r21 - r12) / s
        qx = 0.25 * s
        qy = (r01 + r10) / s
        qz = (r02 + r20) / s
    elif r11 > r22:
        s = (1.0 + r11 - r00 - r22) ** 0.5 * 2.0
        qw = (r02 - r20) / s
        qx = (r01 + r10) / s
        qy = 0.25 * s
        qz = (r12 + r21) / s
    else:
        s = (1.0 + r22 - r00 - r11) ** 0.5 * 2.0
        qw = (r10 - r01) / s
        qx = (r02 + r20) / s
        qy = (r12 + r21) / s
        qz = 0.25 * s
    return qx, qy, qz, qw


def load_times(path):
    times = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            times.append(float(line.split()[0]))
    if not times:
        raise ValueError("No timestamps in {}".format(path))
    return times


def load_kitti_poses(path):
    poses = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 12:
                continue
            v = list(map(float, parts[:12]))
            R = [
                [v[0], v[1], v[2]],
                [v[4], v[5], v[6]],
                [v[8], v[9], v[10]],
            ]
            t = [v[3], v[7], v[11]]
            poses.append((R, t))
    if not poses:
        raise ValueError("No poses in {}".format(path))
    return poses


def convert(pose_file, times_file, out_file):
    times = load_times(times_file)
    poses = load_kitti_poses(pose_file)
    n = min(len(times), len(poses))
    if len(times) != len(poses):
        print(
            "[WARN] times={} poses={}, using first {}".format(
                len(times), len(poses), n
            ),
            file=sys.stderr,
        )

    out_dir = os.path.dirname(os.path.abspath(out_file))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(out_file, "w") as f:
        f.write("# TUM from SC-PGO: timestamp tx ty tz qx qy qz qw\n")
        for i in range(n):
            R, t = poses[i]
            qx, qy, qz, qw = rot_to_quat(R)
            f.write(
                "{:.9f} {:.9f} {:.9f} {:.9f} {:.9f} {:.9f} {:.9f} {:.9f}\n".format(
                    times[i], t[0], t[1], t[2], qx, qy, qz, qw
                )
            )
    print("Wrote {} poses -> {}".format(n, out_file))
    return n


def default_results_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    # .../SC-PGO/utils/python -> .../SC-PGO/Results
    return os.path.normpath(os.path.join(here, "..", "..", "Results"))


def main():
    parser = argparse.ArgumentParser(
        description="Convert SC-PGO Results poses + times.txt to TUM trajectories."
    )
    parser.add_argument(
        "--results-dir",
        default=default_results_dir(),
        help="SC-PGO Results directory (default: ../../Results relative to this script)",
    )
    parser.add_argument(
        "--poses",
        default="",
        help="Single pose file name or path (odom_poses.txt / optimized_poses.txt). "
             "If empty, convert both.",
    )
    parser.add_argument(
        "--times",
        default="times.txt",
        help="Timestamp file name or path (default: times.txt under results-dir)",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Output .tum path (only with --poses). Default: tum/<stem>.tum",
    )
    parser.add_argument(
        "--output-dir",
        default="tum",
        help="Output directory under results-dir when converting both (default: tum)",
    )
    args = parser.parse_args()

    results_dir = os.path.abspath(args.results_dir)
    if not os.path.isdir(results_dir):
        print("[ERROR] results-dir not found: {}".format(results_dir), file=sys.stderr)
        sys.exit(1)

    times_path = args.times
    if not os.path.isabs(times_path):
        times_path = os.path.join(results_dir, times_path)
    if not os.path.isfile(times_path):
        print("[ERROR] times file not found: {}".format(times_path), file=sys.stderr)
        sys.exit(1)

    if args.poses:
        pose_path = args.poses
        if not os.path.isabs(pose_path):
            pose_path = os.path.join(results_dir, pose_path)
        if not os.path.isfile(pose_path):
            print("[ERROR] pose file not found: {}".format(pose_path), file=sys.stderr)
            sys.exit(1)
        if args.output:
            out_path = args.output
            if not os.path.isabs(out_path):
                out_path = os.path.join(results_dir, out_path)
        else:
            stem = os.path.splitext(os.path.basename(pose_path))[0]
            out_path = os.path.join(results_dir, args.output_dir, stem + ".tum")
        convert(pose_path, times_path, out_path)
        return

    # Convert both default files
    pairs = [
        ("odom_poses.txt", "scpgo_odom.tum"),
        ("optimized_poses.txt", "scpgo_optimized.tum"),
    ]
    for pose_name, tum_name in pairs:
        pose_path = os.path.join(results_dir, pose_name)
        if not os.path.isfile(pose_path):
            print("[WARN] skip missing {}".format(pose_path), file=sys.stderr)
            continue
        out_path = os.path.join(results_dir, args.output_dir, tum_name)
        convert(pose_path, times_path, out_path)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("[ERROR] {}".format(e), file=sys.stderr)
        sys.exit(1)
