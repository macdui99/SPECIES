from __future__ import print_function

__author__ = "Maritza Soto (marisotov@gmail.com)"
__date__ = "2020-09-21"
__version__ = "3.0.0"

from builtins import range
import argparse
import os
import sys
import logging
import time
import warnings
warnings.simplefilter("ignore")
import multiprocessing as mp
import numpy as np
from astropy.io import fits, ascii
from astropy.table import Table, hstack, Column
from Spectra import spectra
from CalcParams import multi_run_wrapper

_np=np
import logging
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG)

_real_genfromtxt = _np.genfromtxt
def _jb_genfromtxt(*args, **kwargs):
    path = args[0] if (args and isinstance(args[0], str)) else None
    if path:
        logger.error("JBARNES genfromtxt -> %s", path)
    try:
        return _real_genfromtxt(*args, **kwargs)
    except ValueError:
        if path:
            i, bad = _log_first_non_numeric(path)
            if i:
                logger.error("genfromtxt failed on %s at data line %d: %r", path, i, bad)
        raise

np.genfromtxt = _jb_genfromtxt

# Put this where your _jb_genfromtxt is defined (or a shared utils module)

def _log_first_non_numeric(path):
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            for i, ln in enumerate(f, 1):
                body = ln.split('#', 1)[0].strip()
                if not body:
                    continue
                # flags headers, banners ('abundances'), FeI/NiI labels, etc.
                if any(ch.isalpha() for ch in body):
                    return i, ln.rstrip()
                try:
                    _ = [float(tok) for tok in body.split()]
                except ValueError:
                    return i, ln.rstrip()
    except Exception:
        pass
    return None, None

def genfromtxt_safe(path, **kwargs):
    import numpy as np
    try:
        return np.genfromtxt(path, **kwargs)
    except ValueError:
        where = _log_first_non_numeric(path)
        if where:
            i, bad = where
            logger.error("genfromtxt failed on %s at data line %d: %r",
                         path, i, bad)
        raise
