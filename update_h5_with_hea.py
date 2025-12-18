#!/usr/bin/env python3
"""
Add sampling_frequency, baseline and gain attributes to an existing HDF5 by parsing .hea header files.

Usage (defaults assume running from project root):
    python update_h5_with_hea.py \
        -i training2017_viewer_mV.h5 \
        -r training2017 \
        -o training2017_viewer_mV_with_meta.h5

The script creates a copy of the input HDF5 (output path) and writes attributes into the copy.
"""
import argparse
import glob
import os
import shutil
import re
import h5py
import numpy as np


def find_hea_files(root):
    # recursively find all .hea files under root
    pattern = os.path.join(root, '**', '*.hea')
    files = glob.glob(pattern, recursive=True)
    mapping = {}
    for p in files:
        name = os.path.splitext(os.path.basename(p))[0]
        mapping[name] = p
    return mapping


def parse_hea(hea_path):
    # Try to extract sampling frequency, baseline and gain from the header heuristically.
    fs = None
    baseline = None
    gain = None
    try:
        with open(hea_path, 'r', encoding='utf-8', errors='ignore') as f:
            lines = [l.strip() for l in f if l.strip()]
    except Exception:
        return None, None, None

    if not lines:
        return None, None, None

    # First line: recordname n_signals sampling_frequency [nsamples ...]
    first = lines[0]
    toks = re.split(r'\s+', first)
    # try token 2 (0-based) as sampling freq
    if len(toks) >= 3:
        try:
            fs = float(toks[2])
        except Exception:
            fs = None
    # fallback: search for any integer/float in first line that looks like a sample rate (>=50)
    if fs is None:
        nums = re.findall(r"[-+]?[0-9]*\.?[0-9]+", first)
        for n in nums:
            try:
                v = float(n)
                if v >= 50:  # plausible sampling rates
                    fs = v
                    break
            except Exception:
                pass

    # For gain and baseline, check subsequent signal lines (usually one per signal)
    # Heuristic: find first line after first that contains at least two numeric tokens; interpret them as gain and baseline
    for line in lines[1:4]:  # only check a few lines
        nums = re.findall(r"[-+]?[0-9]*\.?[0-9]+", line)
        if len(nums) >= 2:
            # choose numbers: prefer ints >0 for gain
            try:
                cand_gain = float(nums[0])
                cand_baseline = float(nums[1])
                # sanity checks
                if cand_gain != 0:
                    gain = cand_gain
                baseline = cand_baseline
                break
            except Exception:
                continue

    # If still missing, try to find tokens named 'gain' or 'baseline' (rare)
    if gain is None or baseline is None:
        joined = "\n".join(lines)
        m_gain = re.search(r'gain\s*=\s*([0-9]+\.?[0-9]*)', joined, re.I)
        m_base = re.search(r'baseline\s*=\s*([0-9]+\.?[0-9]*)', joined, re.I)
        if m_gain:
            try:
                gain = float(m_gain.group(1))
            except Exception:
                pass
        if m_base:
            try:
                baseline = float(m_base.group(1))
            except Exception:
                pass

    return fs, baseline, gain


def main():
    p = argparse.ArgumentParser()
    p.add_argument('-i', '--input', default='training2017_viewer_mV.h5', help='input HDF5 file')
    p.add_argument('-r', '--hea_root', default='training2017', help='root folder to search for .hea files')
    p.add_argument('-o', '--output', default=None, help='output HDF5 file (copy)')
    args = p.parse_args()

    in_h5 = args.input
    hea_root = args.hea_root
    out_h5 = args.output or os.path.splitext(in_h5)[0] + '_with_meta.h5'

    if not os.path.exists(in_h5):
        print('Input HDF5 not found:', in_h5)
        return

    # build hea map
    if not os.path.exists(hea_root):
        print('HEA root not found:', hea_root)
        # try current folder as fallback
        hea_root = '.'
    hea_map = find_hea_files(hea_root)
    print(f'Found {len(hea_map)} .hea files under {hea_root}')

    # copy HDF5 to output
    shutil.copy2(in_h5, out_h5)
    print('Copied', in_h5, '->', out_h5)

    # open copy for read/write
    with h5py.File(out_h5, 'r+') as f:
        groups = list(f.keys())
        print('HDF5 groups found:', len(groups))
        updated = 0
        missing = 0
        for g in groups:
            dpath = f"{g}/ecgdata"
            if dpath not in f:
                # try alternative dataset name
                # skip
                missing += 1
                continue
            d = f[dpath]
            recname = g
            if recname in hea_map:
                fs, baseline, gain = parse_hea(hea_map[recname])
                # fallback defaults
                if fs is None:
                    fs = 300.0
                if baseline is None:
                    baseline = 0.0
                if gain is None:
                    gain = 1.0
                # write as 1-element arrays so legacy code that indexes [0] keeps working
                try:
                    d.attrs['sampling_frequency'] = np.array([fs], dtype=np.float64)
                    d.attrs['baseline'] = np.array([baseline], dtype=np.float64)
                    d.attrs['gain'] = np.array([gain], dtype=np.float64)
                    updated += 1
                except Exception as e:
                    print('Failed to write attrs for', recname, e)
            else:
                # no hea found for this record; write defaults
                d.attrs['sampling_frequency'] = np.array([300.0], dtype=np.float64)
                d.attrs['baseline'] = np.array([0.0], dtype=np.float64)
                d.attrs['gain'] = np.array([1.0], dtype=np.float64)
                missing += 1
        print('Updated groups:', updated)
        print('Groups without matching .hea (defaults written):', missing)

    # quick verification on first few groups
    with h5py.File(out_h5,'r') as f:
        groups = list(f.keys())
        for g in groups[:5]:
            d = f[f"{g}/ecgdata"]
            print(g, 'attrs:', dict(d.attrs))

if __name__ == '__main__':
    main()
