"""Create an HDF5 suitable for HDF5 viewers (one group per record, dataset 'ecgdata').

Usage: python make_hdf5_viewer_format.py -i <input_dir> -o <out.h5>

The script looks for .mat files under the input directory (non-recursive by default),
loads the largest numeric array from each .mat using scipy.io.loadmat, or falls back to
reading via wfdb when available. The chosen array is oriented to (samples, leads) and
written as Float64 with gzip compression under group /<record>/ecgdata.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import h5py
import numpy as np
import logging

try:
    from scipy.io import loadmat
except Exception:
    loadmat = None


def choose_largest_array(mat_dict: dict) -> tuple[str, np.ndarray] | None:
    """Return (name, array) of the largest ndarray in mat_dict, or None."""
    best_name = None
    best_arr = None
    best_size = 0
    for k, v in mat_dict.items():
        if k.startswith('__'):
            continue
        if isinstance(v, np.ndarray) and np.isfinite(v).all():
            # numeric ndarray
            size = v.size
            if size > best_size:
                best_size = size
                best_name = k
                best_arr = v
    if best_name is None:
        return None
    return best_name, best_arr


def orient_array(arr: np.ndarray) -> np.ndarray:
    """Return array shaped (samples, leads).
    Heuristics: If arr.ndim == 1 -> (n_samples, 1).
    If 2D and shape[0] < shape[1] assume (leads, samples) and transpose.
    """
    arr = np.asarray(arr)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    if arr.ndim == 2:
        a, b = arr.shape
        # if first dim is small (<=8) assume leads x samples
        if a <= 8 and b > a:
            return arr.T
        # otherwise assume samples x leads
        return arr
    # for higher dims, try to flatten to 2D
    flat = arr.reshape(arr.shape[0], -1)
    return flat


def process_mat(mat_path: Path) -> tuple[np.ndarray, dict] | None:
    """Load .mat and return (signal_array, attrs) or None on failure."""
    if loadmat is None:
        raise RuntimeError('scipy.io.loadmat is required but not available in this Python environment')
    mat = loadmat(str(mat_path))
    chosen = choose_largest_array(mat)
    if chosen is None:
        return None
    name, arr = chosen
    sig = orient_array(arr)
    # convert to float64
    sig = sig.astype(np.float64)
    attrs = {
        'mat_variable': name,
        'n_leads': sig.shape[1],
        'n_samples': sig.shape[0],
    }
    return sig, attrs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input', required=True, help='Input directory with .mat/.hea files')
    parser.add_argument('-o', '--output', required=True, help='Output HDF5 file path')
    parser.add_argument('--recursive', action='store_true', help='Search recursively')
    parser.add_argument('--scale', type=float, default=1.0, help='Multiply signal values by this factor before writing (use 0.001 to convert µV->mV)')
    args = parser.parse_args()

    inp = Path(args.input)
    outp = Path(args.output)
    if not inp.exists():
        raise SystemExit(f'Input path not found: {inp}')

    logging.basicConfig(level=logging.INFO, format='%(message)s')

    mat_files = []
    if args.recursive:
        mat_files = list(inp.rglob('*.mat'))
    else:
        mat_files = list(inp.glob('*.mat'))

    logging.info(f'Found {len(mat_files)} .mat files')
    if len(mat_files) == 0:
        raise SystemExit('No .mat files found')

    # create HDF5 and write groups
    with h5py.File(str(outp), 'w') as h5:
        for mat_path in mat_files:
            rec = mat_path.stem
            try:
                result = process_mat(mat_path)
            except Exception as e:
                logging.warning(f'Failed to process {mat_path.name}: {e}')
                continue
            if result is None:
                logging.warning(f'No numeric array found in {mat_path.name}, skipping')
                continue
            sig, attrs = result
            # apply scaling if requested
            if args.scale != 1.0:
                sig = sig * args.scale
            grp = h5.create_group(rec)
            # choose fixed chunking to match viewer format: (1125, 1) or smaller if signal shorter
            n_samples, n_leads = sig.shape
            chunk_rows = min(1125, max(1, n_samples))
            chunks = (chunk_rows, max(1, n_leads))
            # Use gzip (DEFLATE) with level 9 to match cd_values [9]
            ds = grp.create_dataset('ecgdata', data=sig, compression='gzip', compression_opts=9, chunks=chunks)
            # Do not write dataset attributes to match the example (attributes=[])
            logging.info(f'Wrote {rec}: shape={sig.shape}, chunks={chunks}, compression=DEFLATE(9)')

    logging.info(f'Done. Wrote HDF5: {outp} (size: {outp.stat().st_size} bytes)')


if __name__ == '__main__':
    main()
