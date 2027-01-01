#!/usr/bin/env python
# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
# -*- coding: utf-8 -*-
"""
Persistent Homology Computation Tool using CubicalRipser

This module provides functionality for computing persistent homology of images
and volumes using the CubicalRipser library. It supports various preprocessing
transformations and can handle multiple file formats.
"""

#%%
import numpy as np
import argparse
import os, time
import cripser, tcripser
import re, glob
from functools import partial
from multiprocessing import Pool

# Optional dependency for progress bars
try:
    from tqdm import tqdm
except ImportError:
    # Fallback function if tqdm is not available
    def tqdm(items, **kwargs):
        return items

# Sort key: the numbers in each part of a path (x1_2, x1_10, x2_1), then its text
def num(path):
    return [([int(n) for n in re.findall("[0-9]+", part)], part) for part in os.path.normpath(path).split(os.sep)]

def compute_diagram(image, *, filtration="V", maxdim=3, top_dim=False, embedded=False,
                    software="cubicalripser", n_threads=0):
    if software == "gudhi":
        import gudhi

        if filtration == "V":
            complex_ = gudhi.CubicalComplex(vertices=image)
        else:
            complex_ = gudhi.CubicalComplex(top_dimensional_cells=image)
        intervals = complex_.persistence(homology_coeff_field=2, min_persistence=0)
        return np.asarray([(d, b, e) for d, (b, e) in intervals if d <= maxdim],
                          dtype=float).reshape(-1, 3)

    compute = cripser.computePH if filtration == "V" else tcripser.computePH
    return compute(image, maxdim=maxdim, top_dim=top_dim, embedded=embedded, n_threads=n_threads)


def comp_PH(fn, *, load_options=None, compute_options=None, show=False):
    """Save the diagram alongside a batch input."""
    image, _ = load_vol([fn], **(load_options or {}))
    pd = compute_diagram(image, **(compute_options or {}))
    if show:
        print(pd)
    stem, ext = os.path.splitext(fn)
    np.save(stem + (".ph.npy" if ext.lower() == ".npy" else ".npy"), pd)


# load a series of files to form a volume
def load_vol(fns, transform=None, shift_value=None, threshold=None, threshold_upper_limit=None,
             scaling_factor=1, negative=False, sort=False, origin=None, origin_mask=None):
    """
    Load and preprocess a series of image files to create a volume for persistent homology computation.

    This function supports multiple file formats and various preprocessing transformations
    including distance transforms, thresholding, and geometric transformations.

    Parameters:
    -----------
    fns : list of str
        List of file paths to load and stack into a volume
    transform : str, optional
        Type of transformation to apply:
        - 'distance': Euclidean distance transform from background
        - 'signed_distance': Signed distance transform
        - 'distance_inv'/'signed_distance_inv': Inverted distance transforms
        - 'upward'/'downward': Height-based transforms
        - 'radial'/'radial_inv': Radial distance from origin
        - 'geodesic'/'geodesic_inv': Geodesic distance transforms
    shift_value : float, optional
        Value to add to all pixel values after processing
    threshold : float, optional
        Lower threshold for binarization before distance transform
    threshold_upper_limit : float, optional
        Upper threshold for binarization
    scaling_factor : float, default=1
        Scaling factor to resize the volume (for computational efficiency)
    negative : bool, default=False
        Whether to negate all pixel values
    sort : bool, default=False
        Whether to sort filenames numerically before loading
    origin : tuple, optional
        Origin in array axis order, defaulting to zero on each axis.
    origin_mask : str, optional
        Image whose positive pixels define the origin for a geodesic transform.

    Returns:
    --------
    tuple
        (img_arr, dtype) where:
        - img_arr: numpy array of the processed volume
        - dtype: original data type of the input images
    """
    # Sort filenames numerically if requested
    if sort:
        fns.sort(key=num)

    images = [cripser.load_image(path) for path in fns]
    dtype = images[-1].dtype
    img_arr = images[0] if len(images) == 1 else np.squeeze(np.stack(images, axis=0))
    if transform is not None:
        mask = None
        if transform.startswith("geodesic") and origin_mask is not None:
            mask = cripser.load_image(origin_mask)
        img_arr = cripser.apply_transform(
            img_arr, transform, threshold=threshold, threshold_upper_limit=threshold_upper_limit,
            origin=origin, origin_mask=mask,
        )

    # Final processing steps
    # Convert to float64 for numerical precision
    img_arr = img_arr.astype(np.float64, copy=False)

    # Apply scaling if requested (for computational efficiency)
    if scaling_factor != 1:
        from skimage.transform import rescale
        img_arr = rescale(img_arr, scaling_factor, order=1, mode="reflect", preserve_range=True)

    # Negate values if requested
    if negative:
        img_arr *= -1

    # Shift all values by constant if requested
    if shift_value:
        img_arr += shift_value

    return (img_arr, dtype)

#%%
if __name__ == "__main__":
    """
    Main execution block for persistent homology computation.

    This script can be run from command line with various options for:
    - Input data (images, volumes, numpy arrays)
    - Preprocessing transformations
    - Computation parameters
    - Output format
    """

    # ====================
    # COMMAND LINE ARGUMENT PARSING
    # ====================
    parser = argparse.ArgumentParser(
        description="Compute persistent homology using CubicalRipser",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Single image
    python cr.py image.png

    # Directory of images with distance transform
    python cr.py images/ --transform distance --output result.npy

    # Batch processing multiple directories
    python cr.py dir1/ dir2/ --batch 4 --imgtype jpg

    # Volume with geodesic transform and custom origin
    python cr.py volume/ --transform geodesic --origin 10 20 30
        """
    )

    # Input/Output arguments
    parser.add_argument('input', type=str, nargs="+",
                       help="Input files: numpy array, multiple images, or directory containing images")
    parser.add_argument('--output', '-o', default=None,
                       help="Output file path (.npy or .csv)")
    parser.add_argument('--print', '-p', action='store_true',
                       help="Print output to console")

    # Computation parameters
    parser.add_argument('--filtration', '-f', choices=['V', 'T'], default='V',
                       help="Cubical construction: V (vertex values) or T (top-dimensional cell values)")
    parser.add_argument('--top_dim', action='store_true',
                       help="Compute top-dimensional homology")
    parser.add_argument('--embedded', '-e', action='store_true',
                       help='Compute for the Alexander dual complex')
    parser.add_argument('--maxdim', '-m', default=3, type=int,
                       help="Maximum dimension for homology computation (default: 3)")
    parser.add_argument('--software', type=str, default="cubicalripser",
                       choices=["cubicalripser", "gudhi"],
                       help="Software backend for computation")

    # Data preprocessing arguments
    parser.add_argument('--negative', '-n', action='store_true',
                       help='Negate all pixel values')
    parser.add_argument('--sort', '-s', action='store_true',
                       help="Sort file names numerically before stacking")
    parser.add_argument('--transform', '-tr',
                       choices=[None, 'distance', 'signed_distance', 'distance_inv', 'signed_distance_inv',
                               'radial', 'radial_inv', 'geodesic', 'geodesic_inv', 'upward', 'downward'],
                       help="Preprocessing transformation to apply")
    parser.add_argument('--shift_value', '-sv', default=None, type=float,
                       help='Constant value added to all pixels after processing')
    parser.add_argument('--scaling_factor', '-sf', default=1, type=float,
                       help="Scaling factor for computational efficiency (default: 1)")

    # Thresholding arguments
    parser.add_argument('--threshold', '-th', type=float, default=None,
                       help='Lower threshold for binarization (used with transforms)')
    parser.add_argument('--threshold_upper_limit', '-thu', type=float, default=None,
                       help='Upper threshold for binarization')

    # Geometric transform arguments
    parser.add_argument('--origin', type=int, nargs='+',
                       help='Origin coordinates in array axis order for radial or geodesic transforms')
    parser.add_argument('--origin_mask', '-om', type=str, default=None,
                       help='Image specifying the origin region for geodesic transforms')

    # Batch processing arguments
    parser.add_argument('--batch', '-b', type=int, default=0,
                       help='Enable batch processing with the specified number of worker processes (0=disabled)')
    parser.add_argument('--imgtype', '-it', type=str, default=None,
                       help='Image file extension for batch processing (default: png)')

    args = parser.parse_args()
    if args.batch < 0:
        parser.error("--batch must be nonnegative")
    if args.maxdim < 0:
        parser.error("--maxdim must be nonnegative")
    if args.software == "gudhi" and (args.top_dim or args.embedded):
        parser.error("--top_dim and --embedded require the cubicalripser backend")
    if args.batch and args.output:
        parser.error("--batch writes each diagram next to its input; omit --output")

    load_options = dict(
        transform=args.transform, shift_value=args.shift_value, threshold=args.threshold,
        threshold_upper_limit=args.threshold_upper_limit, scaling_factor=args.scaling_factor,
        negative=args.negative, sort=args.sort, origin=args.origin, origin_mask=args.origin_mask,
    )
    compute_options = dict(
        filtration=args.filtration, maxdim=args.maxdim, top_dim=args.top_dim,
        embedded=args.embedded, software=args.software,
        # Worker processes in batch mode take one core each.
        n_threads=1 if args.batch > 1 else 0,
    )

    # ====================
    # BATCH PROCESSING MODE
    # ====================
    if args.batch > 0:
        """
        Batch processing mode: process multiple image files in parallel
        Each image is processed independently and results saved separately
        """
        fns = []

        # Default image type for batch processing
        if args.imgtype is None:
            args.imgtype = "png"

        # Collect all image files from input directories
        for dn in args.input:
            fns.extend(glob.glob(os.path.join(glob.escape(dn), "**/*.{}".format(args.imgtype)), recursive=True))

        if args.imgtype.lower() == "npy":
            fns = [path for path in fns if not path.lower().endswith(".ph.npy")]
        if not fns:
            parser.error("no matching batch input files")
        worker = partial(comp_PH, load_options=load_options, compute_options=compute_options, show=args.print)
        print(f"Processing {len(fns)} images using {args.batch} workers...")
        with Pool(args.batch) as pool:
            for _ in tqdm(pool.imap_unordered(worker, fns), total=len(fns)):
                pass

        print("Batch processing completed!")
        exit(0)

    # ====================
    # SINGLE VOLUME PROCESSING MODE
    # ====================

    # Handle directory input
    if os.path.isdir(args.input[0]):
        # Set default output name based on directory name
        if args.output is None:
            args.output = os.path.basename(os.path.normpath(args.input[0]))

        # Collect files from directory
        if args.imgtype is not None:
            # Search for specific image type recursively
            fns = glob.glob(os.path.join(glob.escape(args.input[0]), "**/*.{}".format(args.imgtype)), recursive=True)
        else:
            # Get all files in directory
            fns = os.listdir(args.input[0])
            fns = [os.path.join(args.input[0], f) for f in fns]
        fns.sort(key=num)
    else:
        # Direct file list input
        fns = args.input

    if not fns:
        parser.error("no matching input files")

    # Load and preprocess the volume
    img_arr, _ = load_vol(fns, **load_options)
    print("input shape:", img_arr.shape)
    print("Computing persistent homology for {}...".format(fns[0]))
    start = time.time()
    res = compute_diagram(img_arr, **compute_options)
    print("Persistence intervals by dimension:", [int(np.sum(res[:, 0] == i))
                                                for i in range(min(args.maxdim, img_arr.ndim - 1) + 1)])

    print("Computation took: {:.2f} seconds".format(time.time() - start))

    # ====================
    # SAVE RESULTS
    # ====================
    if args.output is not None:
        if args.output.endswith(".csv"):
            columns = ["dim", "birth", "death"]
            if args.software != "gudhi":
                axes = "xyzw" if img_arr.ndim == 4 else "xyz"
                columns.extend(f"{endpoint}_{axis}" for endpoint in ("birth", "death") for axis in axes)
            formats = ["%d", "%.17g", "%.17g"] + ["%d"] * (len(columns) - 3)
            np.savetxt(args.output, res, delimiter=",", fmt=formats, header=",".join(columns))
        else:
            # Save as NumPy binary format (.npy)
            np.save(args.output, res)

        print(f"Results saved to: {args.output}")

    if args.print:
        print(res)

    print("Persistent homology computation completed successfully!")
