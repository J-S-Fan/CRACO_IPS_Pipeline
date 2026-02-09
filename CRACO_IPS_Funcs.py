"""
CRACO IPS (Interplanetary Scintillation) Analysis Library
==========================================================

A modular library for detecting and characterizing interplanetary scintillation
in CRACO radio interferometry data.

Modules:
    - UVFITSLoader: Load UVFITS data and extract metadata
    - IPSFilterCalculator: Compute IPS bandpass frequencies from solar elongation
    - RFIFlagger: Identify and flag radio frequency interference
    - IPSImager: Create imaging plans and generate image cubes
    - VariabilityMapper: Compute bandpass-filtered variability maps
    - SourceFinder: Detect sources using PyBDSF
    - TimeseriesAnalyzer: Extract and analyze source lightcurves

Example Usage::

    from CRACO_IPS_Funcs import (
        UVFITSLoader, IPSFilterCalculator, RFIFlagger,
        IPSImager, VariabilityMapper, SourceFinder, TimeseriesAnalyzer
    )

    loader = UVFITSLoader("path/to/data.uvfits")

    ips_calc = IPSFilterCalculator(loader.ra_deg, loader.dec_deg, loader.t_start, loader.dt)
    params = ips_calc.compute(nt=1000)

    flagger = RFIFlagger(loader.canduvfits, loader.nchan)
    rfi = flagger.compute_flags(tstart=0, tend=500)

    imager = IPSImager(loader.canduvfits, npix=256, fov="1.1deg")
    imgcube = imager.generate_cube(tstart=0, tend=500, flagchan_str=rfi.flagchan_str)

    var_mapper = VariabilityMapper(params.hp_hz, params.lp_hz, loader.fs)
    var_image = var_mapper.compute(imgcube)

    finder = SourceFinder(var_image, imager.wcs, imager.synth_beam_maj, imager.synth_beam_min)
    sources = finder.find_sources()

    analyzer = TimeseriesAnalyzer(imgcube, loader.dt, params.hp_hz, params.lp_hz)
    for src in sources:
        results = analyzer.analyze_source(src.xi, src.yi)
"""

import os
import json
import tempfile
import warnings
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Dict, Any, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.ndimage import median_filter, binary_dilation
from scipy.signal import butter, sosfiltfilt, welch
from iqrm import iqrm_mask

from astropy.io import fits
from astropy.time import Time
from astropy.coordinates import SkyCoord, get_sun
import astropy.units as u

from req_code import craco_cand
from req_code import craco_plan
from req_code.cmdline import strrange

warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def chans_to_strrange(chans: List[int]) -> str:
    """
    Convert list of channel indices to compact string range format.
    
    Parameters:
        chans: List of channel indices (e.g., [0, 1, 2, 5, 10, 11, 12])
        
    Returns:
        Compact string format (e.g., '0-2,5,10-12')
        
    Example:
        >>> chans_to_strrange([0, 1, 2, 5, 10, 11, 12])
        '0-2,5,10-12'
    """
    chans = sorted(set(int(c) for c in chans))
    if not chans:
        return ""
    
    out, start, prev = [], chans[0], chans[0]
    for c in chans[1:]:
        if c == prev + 1:
            prev = c
        else:
            out.append(f"{start}-{prev}" if start != prev else f"{start}")
            start = prev = c
    out.append(f"{start}-{prev}" if start != prev else f"{start}")
    return ",".join(out)


def strrange_to_chans(s: str) -> List[int]:
    """
    Convert string range format back to list of channel indices.
    
    Parameters:
        s: String range format (e.g., '0-2,5,10-12')
        
    Returns:
        List of channel indices (e.g., [0, 1, 2, 5, 10, 11, 12])
    """
    if not s or not s.strip():
        return []
    
    chans = []
    for part in s.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-")
            chans.extend(range(int(start), int(end) + 1))
        else:
            chans.append(int(part))
    return sorted(set(chans))


def compute_per_channel_metric(data: np.ndarray) -> np.ndarray:
    """
    Compute robust per-channel amplitude metric using MAD -> sigma.
    
    Uses the Median Absolute Deviation (MAD) as a robust estimator of
    the standard deviation for each frequency channel.
    
    Parameters:
        data: Visibility data with shape (nbl, nchan, npol, nt) or (nbl, nchan, nt)
        
    Returns:
        Per-channel sigma estimate with shape (nchan,)
        
    Notes:
        - Uses 1.4826 * MAD as sigma estimate (valid for Gaussian distribution)
        - Channels with insufficient data are set to NaN
    """
    amp = np.abs(data.filled(np.nan) if isinstance(data, np.ma.MaskedArray) 
                 else np.asarray(data)).astype(np.float64)
    
    if amp.ndim == 3:
        amp = amp[:, :, None, :]
    if amp.ndim != 4:
        raise ValueError(f"Expected 3D or 4D data, got shape {amp.shape}")

    nchan = amp.shape[1]
    v = np.moveaxis(amp, 1, 0).reshape(nchan, -1)
    
    med = np.nanmedian(v, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(v - med), axis=1)
    
    # Invalidate channels with insufficient data
    finite = np.isfinite(v).sum(axis=1)
    mad[finite < max(100, v.shape[1] // 100)] = np.nan
    
    return 1.4826 * mad


def pick_background_refs(
    var_img: np.ndarray,
    x: float,
    y: float,
    beam_fwhm_pix: float,
    n_refs: int = 4,
    sep_fwhm: float = 4.0,
    patch: int = 5
) -> List[Tuple[int, int]]:
    """
    Select quiet background reference pixels around a source.
    
    Tests 8 directions (cardinal + diagonal) at sep_fwhm × beam_fwhm distance,
    returns the n_refs positions with lowest local RMS (avoiding sidelobes/sources).
    
    Parameters:
        var_img: (ny, nx) variability map
        x, y: Source pixel coordinates
        beam_fwhm_pix: Beam FWHM in pixels
        n_refs: Number of references to return (default: 4)
        sep_fwhm: Separation in beam FWHM units (default: 4.0)
        patch: Patch size for local RMS scoring (default: 5)
        
    Returns:
        List of (x, y) tuples for the quietest background positions
    """
    ny, nx = var_img.shape
    r = int(round(sep_fwhm * beam_fwhm_pix))
    h = patch // 2
    
    # 8 candidate directions (cardinal + diagonal)
    candidates = [
        (x, y - r), (x + r, y), (x, y + r), (x - r, y),
        (x + r, y - r), (x + r, y + r), (x - r, y + r), (x - r, y - r),
    ]
    
    scored = []
    for xx, yy in candidates:
        xx, yy = int(round(xx)), int(round(yy))
        if xx - h < 0 or yy - h < 0 or xx + h >= nx or yy + h >= ny:
            continue
        tile = var_img[yy - h : yy + h + 1, xx - h : xx + h + 1]
        scored.append((np.nanstd(tile), xx, yy))
    
    scored.sort(key=lambda t: t[0])
    return [(xx, yy) for _, xx, yy in scored[:n_refs]]


def butterworth_bandpass(
    data: np.ndarray,
    fs: float,
    hp_cutoff: float,
    lp_cutoff: float,
    order: int = 2
) -> np.ndarray:
    """
    Apply Butterworth bandpass filter to data.
    
    Parameters:
        data: 1D or 2D array (time along axis 0)
        fs: Sampling frequency (Hz)
        hp_cutoff: High-pass cutoff frequency (Hz)
        lp_cutoff: Low-pass cutoff frequency (Hz)
        order: Filter order (default: 2)
        
    Returns:
        Filtered data with same shape as input
    """
    if not (0 < hp_cutoff < lp_cutoff < 0.5 * fs):
        raise ValueError(f"Invalid filter band: hp={hp_cutoff}, lp={lp_cutoff}, nyq={0.5*fs}")
    
    sos = butter(order, [hp_cutoff, lp_cutoff], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, data, axis=0)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class IPSFilterParams:
    """Parameters for IPS bandpass filtering."""
    fs: float                  # Sampling frequency (Hz)
    fnyq: float               # Nyquist frequency (Hz)
    T: float                  # Observation duration (s)
    elong_deg: float          # Solar elongation (degrees)
    hp_hz: float              # High-pass cutoff (Hz)
    lp_hz: float              # Low-pass cutoff (Hz)
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            'fs': self.fs,
            'fnyq': self.fnyq,
            'T': self.T,
            'elong_deg': self.elong_deg,
            'hp_hz': self.hp_hz,
            'lp_hz': self.lp_hz,
        }


@dataclass
class RFIFlagResult:
    """Results from RFI flagging."""
    flagged_channels: List[int]   # List of flagged channel indices
    flagchan_str: str             # String range format
    n_flagged: int                # Number of flagged channels
    n_total: int                  # Total number of channels
    edge_flags: np.ndarray        # Boolean array of edge-flagged channels
    iqrm_flags: np.ndarray        # Boolean array of IQRM-flagged channels
    metric: np.ndarray            # Per-channel metric values
    baseline: np.ndarray          # Baseline estimate
    
    @property
    def flag_fraction(self) -> float:
        """Fraction of channels that are flagged."""
        return self.n_flagged / self.n_total if self.n_total > 0 else 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary (for JSON serialization)."""
        return {
            'flagged_channels': self.flagged_channels,
            'flagchan_str': self.flagchan_str,
            'n_flagged': self.n_flagged,
            'n_total': self.n_total,
            'flag_fraction': self.flag_fraction,
        }


@dataclass
class SourceInfo:
    """Information about a detected source."""
    id: int
    x: float                   # Pixel x coordinate
    y: float                   # Pixel y coordinate
    xi: int                    # Rounded pixel x
    yi: int                    # Rounded pixel y
    ra: float                  # RA in degrees
    dec: float                 # Dec in degrees
    ra_hms: str = ""          # RA in HMS format
    dec_dms: str = ""         # Dec in DMS format
    peak_flux: float = np.nan  # Peak flux in variability map
    total_flux: float = np.nan # Total integrated flux
    bg_refs: List[Tuple[int, int]] = field(default_factory=list)  # Background reference pixels
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'id': self.id,
            'x': self.x, 'y': self.y,
            'xi': self.xi, 'yi': self.yi,
            'ra': self.ra, 'dec': self.dec,
            'ra_hms': self.ra_hms, 'dec_dms': self.dec_dms,
            'peak_flux': self.peak_flux,
            'total_flux': self.total_flux,
            'bg_refs': self.bg_refs,
        }


# =============================================================================
# UVFITS LOADER
# =============================================================================

class UVFITSLoader:
    """
    Load UVFITS data and extract observation metadata.
    
    This class wraps the CRACO CandUvfits reader and provides easy access
    to commonly needed metadata like timing, frequency, and pointing information.
    
    Parameters:
        uvfits_path: Path to the UVFITS file
        
    Attributes:
        canduvfits: The underlying CandUvfits object
        dt: Sample interval in seconds
        fs: Sampling frequency in Hz
        nchan: Number of frequency channels
        nblocks: Total number of time samples
        fmin, fmax: Frequency range in Hz
        freqs_mhz: Array of channel frequencies in MHz
        phase_center: SkyCoord of the pointing center
        ra_deg, dec_deg: Pointing center in degrees
        t_start: Observation start time (astropy Time)
        
    Example:
        >>> loader = UVFITSLoader("data.uvfits")
        >>> print(f"Observation: {loader.nblocks} samples at {loader.dt*1e3:.2f} ms")
        >>> print(f"Pointing: {loader.phase_center.to_string('hmsdms')}")
    """
    
    def __init__(self, uvfits_path: Union[str, Path]):
        self.uvfits_path = Path(uvfits_path)
        if not self.uvfits_path.exists():
            raise FileNotFoundError(f"UVFITS file not found: {self.uvfits_path}")
        
        # Load the data
        self.canduvfits = craco_cand.CandUvfits(uvfits=str(self.uvfits_path))
        
        # Timing parameters
        self.dt = float(self.canduvfits.tsamp)
        self.fs = 1.0 / self.dt
        
        # Frequency parameters
        self.nchan = int(self.canduvfits.nchan)
        self.fmin = float(self.canduvfits.fmin)
        self.fmax = float(self.canduvfits.fmax)
        self.freqs_hz = np.array(self.canduvfits.plan.freqs, dtype=np.float64)
        self.freqs_mhz = self.freqs_hz / 1e6
        self.center_freq_hz = 0.5 * (self.fmin + self.fmax)
        
        # Data range
        self.sample_start = int(getattr(self.canduvfits, "sample_start", 0))
        self.nblocks = int(self.canduvfits.uvsource.nblocks)
        self.sample_end = self.sample_start + self.nblocks - 1
        
        # Pointing and timing
        self.phase_center = self.canduvfits.uvsource.target_skycoord
        self.ra_deg = self.phase_center.ra.deg
        self.dec_deg = self.phase_center.dec.deg
        self.t_start = self.canduvfits.uvsource.tstart
    
    def get_snippet(self, tstart: int, tend: int) -> np.ndarray:
        """
        Load a time snippet of visibility data.
        
        Parameters:
            tstart: Start sample index
            tend: End sample index (inclusive)
            
        Returns:
            Visibility data array
        """
        self.canduvfits.snippet(int(tstart), int(tend))
        return self.canduvfits.data
    
    def normalize_time_range(self, tstart: int, tend: int) -> Tuple[int, int]:
        """
        Normalize time range to valid data indices.
        
        Parameters:
            tstart: Requested start sample
            tend: Requested end sample
            
        Returns:
            (valid_start, valid_end) tuple
        """
        # Adjust for sample_start offset if needed
        if self.sample_start != 0:
            tstart = tstart + self.sample_start
            tend = tend + self.sample_start
        
        # Clip to valid range
        valid_start = max(tstart, self.sample_start)
        valid_end = min(tend, self.sample_end)
        
        if valid_end < valid_start:
            raise ValueError(f"Invalid range: tstart={valid_start} > tend={valid_end}")
        
        return valid_start, valid_end
    
    def summary(self) -> str:
        """Return a summary string of the observation metadata."""
        lines = [
            f"UVFITS: {self.uvfits_path.name}",
            f"  Frequency: {self.fmin/1e6:.1f} – {self.fmax/1e6:.1f} MHz ({self.nchan} channels)",
            f"  Time resolution: {self.dt*1e3:.2f} ms ({self.fs:.2f} Hz)",
            f"  Total samples: {self.nblocks}",
            f"  Phase center: {self.phase_center.to_string('hmsdms')}",
            f"  Start time: {self.t_start.iso}",
        ]
        return "\n".join(lines)
    
    def __repr__(self) -> str:
        return f"UVFITSLoader('{self.uvfits_path}')"


# =============================================================================
# IPS FILTER CALCULATOR
# =============================================================================

class IPSFilterCalculator:
    """
    Calculate IPS bandpass filter parameters based on solar elongation.
    
    The IPS signal is concentrated in a specific frequency band that depends
    on the angular distance from the Sun (solar elongation). Sources closer
    to the Sun have faster scintillation timescales (higher frequencies).
    
    Parameters:
        ra_deg: Right Ascension in degrees
        dec_deg: Declination in degrees
        t_obs: Observation time (astropy Time object)
        dt: Sample interval in seconds
        
    Example:
        >>> calc = IPSFilterCalculator(180.0, -45.0, Time("2024-01-15"), 0.001728)
        >>> params = calc.compute(nt=1000)
        >>> print(f"Elongation: {params.elong_deg:.1f}°, Filter: {params.hp_hz:.3f}-{params.lp_hz:.2f} Hz")
    """
    
    # Default elongation-dependent low-pass cutoffs
    ELONG_LP_MAP = [
        (60, 2.0),   # elong >= 60° : LP = 2 Hz
        (30, 4.0),   # elong >= 30° : LP = 4 Hz
        (0, 8.0),    # elong < 30°  : LP = 8 Hz
    ]
    
    def __init__(
        self,
        ra_deg: float,
        dec_deg: float,
        t_obs: Time,
        dt: float
    ):
        self.ra_deg = ra_deg
        self.dec_deg = dec_deg
        self.t_obs = t_obs
        self.dt = dt
        self.fs = 1.0 / dt
        self.fnyq = 0.5 * self.fs
        
        # Compute solar elongation
        self.target = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
        self.sun = get_sun(t_obs)
        self.elongation = self.target.separation(self.sun).deg
    
    def compute(
        self,
        nt: int,
        hp_min_cycles: float = 3.0,
        hp_floor: float = 0.1,
        lp_margin: float = 0.8,
        safety_factor: float = 0.25
    ) -> IPSFilterParams:
        """
        Compute IPS bandpass filter parameters.
        
        Parameters:
            nt: Number of time samples
            hp_min_cycles: Minimum cycles for high-pass (default: 3.0)
            hp_floor: Minimum high-pass cutoff Hz (default: 0.1)
            lp_margin: Nyquist margin for low-pass (default: 0.8)
            safety_factor: HP/LP safety margin (default: 0.25)
            
        Returns:
            IPSFilterParams object with filter parameters
        """
        T = nt * self.dt  # Total observation duration
        elong = self.elongation
        
        # High-pass: remove slow drifts, ensure minimum cycles across observation
        hp = max(hp_min_cycles / T, hp_floor)
        
        # Low-pass: from elongation-based lookup or Nyquist limit
        lp_elong = self._get_lp_from_elongation()
        lp = min(lp_elong, lp_margin * self.fnyq)
        
        # Safety: ensure HP << LP
        if hp >= safety_factor * lp:
            hp = safety_factor * lp
        
        return IPSFilterParams(
            fs=self.fs, fnyq=self.fnyq, T=T,
            elong_deg=elong, hp_hz=hp, lp_hz=lp
        )
    
    def _get_lp_from_elongation(self) -> float:
        """Get low-pass cutoff based on solar elongation."""
        for elong_thresh, lp in self.ELONG_LP_MAP:
            if self.elongation >= elong_thresh:
                return lp
        return self.ELONG_LP_MAP[-1][1]
    
    def __repr__(self) -> str:
        return f"IPSFilterCalculator(elong={self.elongation:.1f}°)"


# =============================================================================
# RFI FLAGGER
# =============================================================================

class RFIFlagger:
    """
    Identify and flag radio frequency interference in visibility data.
    
    Uses a robust statistical approach:
    1. Compute per-channel variability from multiple time snippets
    2. Estimate baseline using median filter
    3. Flag outliers using IQRM (Inter-Quartile Range Masking)
    4. Optionally dilate flags to catch RFI edges
    5. Always flag band edges
    
    Parameters:
        canduvfits: CandUvfits object with loaded data
        nchan: Number of frequency channels
        
    Example:
        >>> flagger = RFIFlagger(loader.canduvfits, loader.nchan)
        >>> result = flagger.compute_flags(tstart=0, tend=500)
        >>> print(f"Flagged {result.n_flagged}/{result.n_total} channels")
    """
    
    def __init__(
        self,
        canduvfits: craco_cand.CandUvfits,
        nchan: int,
        freqs_mhz: Optional[np.ndarray] = None
    ):
        self.canduvfits = canduvfits
        self.nchan = nchan
        self.freqs_mhz = freqs_mhz
    
    def compute_flags(
        self,
        tstart: int,
        tend: int,
        n_samples: int = 6,
        nt_per_sample: int = 200,
        baseline_width: int = 45,
        iqrm_radius: int = 15,
        iqrm_thresh: float = 4.5,
        dilate: int = 1,
        edge_flag_frac: float = 0.02,
        verbose: bool = True
    ) -> RFIFlagResult:
        """
        Compute RFI flags for the specified time range.
        
        Parameters:
            tstart, tend: Time range to analyze
            n_samples: Number of snippets to sample (default: 6)
            nt_per_sample: Samples per snippet (default: 200)
            baseline_width: Median filter width for baseline (default: 45)
            iqrm_radius: IQRM neighbor radius (default: 15)
            iqrm_thresh: IQRM threshold in sigma (default: 4.5)
            dilate: Dilation radius for flags (default: 1)
            edge_flag_frac: Fraction of band edges to flag (default: 0.02)
            verbose: Print progress messages (default: True)
            
        Returns:
            RFIFlagResult with flagging information
        """
        # Sample multiple snippets across the observation
        max_start = max(tend - nt_per_sample + 1, tstart)
        sample_starts = np.unique(np.linspace(tstart, max_start, n_samples, dtype=int))
        
        metrics = []
        used_snippets = []
        
        if verbose:
            print("Computing per-channel metrics:")
        
        for s in sample_starts:
            e = min(s + nt_per_sample - 1, tend)
            try:
                self.canduvfits.snippet(int(s), int(e))
                m = compute_per_channel_metric(self.canduvfits.data)
                if np.isfinite(m).sum() >= max(10, self.nchan // 4):
                    metrics.append(m)
                    used_snippets.append((int(s), int(e)))
                    if verbose:
                        print(f"  ✓ {s}–{e}: {np.isfinite(m).sum()}/{self.nchan} valid channels")
                else:
                    if verbose:
                        print(f"  ✗ {s}–{e}: too sparse")
            except Exception as ex:
                if verbose:
                    print(f"  ✗ {s}–{e}: {type(ex).__name__}")
        
        if not metrics:
            raise RuntimeError("All snippets failed; cannot compute RFI metric.")
        
        metric_med = np.nanmedian(np.vstack(metrics), axis=0)
        
        # Edge flags
        n_edge = int(edge_flag_frac * self.nchan)
        edge_flags = np.zeros(self.nchan, dtype=bool)
        edge_flags[:n_edge] = True
        edge_flags[-n_edge:] = True
        
        # Compute baseline and residuals
        w = baseline_width if baseline_width % 2 == 1 else baseline_width + 1
        baseline = median_filter(metric_med, size=max(3, w), mode="reflect")
        resid = metric_med - baseline
        
        # IQRM flagging
        iqrm_flags, _ = iqrm_mask(
            resid.astype(np.float64),
            radius=iqrm_radius,
            threshold=iqrm_thresh,
            ignorechans=np.where(edge_flags)[0].tolist()
        )
        
        # Dilate
        if dilate > 0:
            struct = np.ones(2 * dilate + 1, dtype=bool)
            iqrm_flags = binary_dilation(iqrm_flags, structure=struct) & ~edge_flags
        
        # Combine flags
        final_flags = edge_flags | iqrm_flags
        flagged_channels = np.where(final_flags)[0].tolist()
        flagchan_str = chans_to_strrange(flagged_channels)
        
        if verbose:
            print(f"\nRFI Flagging Summary:")
            print(f"  Edge channels: {n_edge} per side")
            print(f"  IQRM: radius={iqrm_radius}, thresh={iqrm_thresh}, dilate={dilate}")
            print(f"  Total flagged: {len(flagged_channels)}/{self.nchan} channels")
        
        return RFIFlagResult(
            flagged_channels=flagged_channels,
            flagchan_str=flagchan_str,
            n_flagged=len(flagged_channels),
            n_total=self.nchan,
            edge_flags=edge_flags,
            iqrm_flags=iqrm_flags,
            metric=metric_med,
            baseline=baseline,
        )
    
    def plot_flags(
        self,
        result: RFIFlagResult,
        save_path: Optional[Union[str, Path]] = None,
        figsize: Tuple[float, float] = (12, 3)
    ) -> plt.Figure:
        """
        Create diagnostic plot of RFI flagging.
        
        Parameters:
            result: RFIFlagResult from compute_flags()
            save_path: Path to save figure (optional)
            figsize: Figure size (default: (12, 3))
            
        Returns:
            matplotlib Figure object
        """
        # Sort by frequency if we have frequency info
        if self.freqs_mhz is not None:
            order = np.argsort(self.freqs_mhz)
            f_sorted = self.freqs_mhz[order]
            x_label = "Frequency (MHz)"
        else:
            order = np.arange(self.nchan)
            f_sorted = order
            x_label = "Channel"
        
        m_sorted = result.metric[order]
        b_sorted = result.baseline[order]
        flags_sorted = (result.edge_flags | result.iqrm_flags)[order]
        edge_sorted = result.edge_flags[order]
        
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
        ax.plot(f_sorted, m_sorted, lw=0.8, label="Per-channel σ(|vis|)")
        ax.plot(f_sorted, b_sorted, lw=1.2, label="Baseline")
        
        # Shade flagged regions
        for flags, alpha, color, label in [
            (flags_sorted, 0.3, 'red', 'Flagged'),
            (edge_sorted, 0.15, 'gray', 'Edge')
        ]:
            if flags.any():
                idx = np.where(flags)[0]
                first = True
                for seg_start, seg_end in zip(
                    np.r_[idx[0], idx[np.where(np.diff(idx) > 1)[0] + 1]],
                    np.r_[idx[np.where(np.diff(idx) > 1)[0]], idx[-1]]
                ):
                    ax.axvspan(f_sorted[seg_start], f_sorted[seg_end], 
                               alpha=alpha, color=color, lw=0,
                               label=label if first else None)
                    first = False
        
        ax.set_xlabel(x_label)
        ax.set_ylabel("σ(|vis|)")
        ax.legend(loc="upper right", frameon=False)
        ax.grid(True, alpha=0.3)
        ax.set_title(f"RFI Flagging: {result.n_flagged}/{result.n_total} channels flagged")
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        
        return fig
    
    def save_flags(
        self,
        result: RFIFlagResult,
        output_dir: Union[str, Path],
        prefix: str = "flagchan",
        params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Path]:
        """
        Save RFI flags to files.
        
        Parameters:
            result: RFIFlagResult to save
            output_dir: Directory to save files
            prefix: Filename prefix (default: "flagchan")
            params: Additional parameters to include in metadata
            
        Returns:
            Dictionary of saved file paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        paths = {}
        
        # String range format
        strrange_path = output_dir / f"{prefix}.strrange.txt"
        strrange_path.write_text(result.flagchan_str + "\n")
        paths['strrange'] = strrange_path
        
        # Index list
        indices_path = output_dir / f"{prefix}.indices.txt"
        indices_path.write_text("\n".join(map(str, result.flagged_channels)) + "\n")
        paths['indices'] = indices_path
        
        # Metadata JSON
        meta = result.to_dict()
        if params:
            meta['params'] = params
        
        meta_path = output_dir / f"{prefix}.meta.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        paths['meta'] = meta_path
        
        return paths


# =============================================================================
# IPS IMAGER
# =============================================================================

class IPSImager:
    """
    Create imaging plan and generate image cubes from visibility data.
    
    Handles the conversion of visibility data to "dirty images" using the
    CRACO imaging pipeline, including RFI flagging and calibration.
    
    Parameters:
        canduvfits: CandUvfits object with loaded data
        npix: Image size in pixels (default: 256)
        fov: Field of view (default: "1.1deg")
        
    Attributes:
        plan: The PipelinePlan object
        wcs: World Coordinate System for the images
        synth_beam_maj, synth_beam_min: Synthesized beam sizes
        pixel_scale: Pixel scale in arcsec
        beam_maj_pix, beam_min_pix: Beam sizes in pixels
        
    Example:
        >>> imager = IPSImager(loader.canduvfits, npix=256, fov="1.1deg")
        >>> cube = imager.generate_cube(tstart=0, tend=500, flagchan_str="0-5,280-287")
        >>> print(f"Generated cube: {cube.shape}")
    """
    
    def __init__(
        self,
        canduvfits: craco_cand.CandUvfits,
        npix: int = 256,
        fov: str = "1.1deg"
    ):
        self.canduvfits = canduvfits
        self.npix = npix
        self.fov = fov
        
        self.plan = None
        self.wcs = None
        self.synth_beam_maj = None
        self.synth_beam_min = None
        self.pixel_scale = None
        self.beam_maj_pix = None
        self.beam_min_pix = None
    
    def setup_plan(self, sample_idx: Optional[int] = None) -> None:
        """
        Initialize the imaging plan.
        
        Parameters:
            sample_idx: Sample index to use for plan initialization
                        (default: middle of the data)
        """
        if sample_idx is None:
            sample_idx = self.canduvfits.uvsource.nblocks // 2
        
        # Load a snippet to initialize
        self.canduvfits.snippet(sample_idx, sample_idx + 1)
        
        plan_values = f"--ndm 1 --nt 1 --npix {self.npix} --fov {self.fov}"
        self.plan = craco_plan.PipelinePlan(self.canduvfits.datauvsource, values=plan_values)
        
        # Extract beam parameters
        self.synth_beam_maj = self.plan.image_params.lparams.synth_beam
        self.synth_beam_min = self.plan.image_params.mparams.synth_beam
        self.pixel_scale = self.plan.image_params.lparams.img_pix_size
        self.beam_maj_pix = self.synth_beam_maj.arcsec / self.pixel_scale.arcsec
        self.beam_min_pix = self.synth_beam_min.arcsec / self.pixel_scale.arcsec
        
        self.wcs = self.plan.wcs
    
    def generate_cube(
        self,
        tstart: int,
        tend: int,
        flagchan_str: Optional[str] = None,
        cal_file: Optional[Union[str, Path]] = None,
        chunk_size: int = 300,
        dm: float = 0.0,
        verbose: bool = True
    ) -> np.ndarray:
        """
        Generate an image cube from visibility data.
        
        Parameters:
            tstart, tend: Time range to process
            flagchan_str: Channel flags in string range format (optional)
            cal_file: Path to calibration file (optional)
            chunk_size: Number of samples per chunk (default: 300)
            dm: Dispersion measure for dedispersion (default: 0.0)
            verbose: Print progress (default: True)
            
        Returns:
            Image cube with shape (nt, ny, nx)
        """
        if self.plan is None:
            self.setup_plan((tstart + tend) // 2)
        
        nt_total = tend - tstart + 1
        n_chunks = (nt_total + chunk_size - 1) // chunk_size
        
        if verbose:
            print(f"Processing {nt_total} samples in {n_chunks} chunks")
        
        imgcube_list = []
        
        for chunk_start in range(tstart, tend + 1, chunk_size):
            chunk_end = min(chunk_start + chunk_size - 1, tend)
            
            # Ensure even number of samples
            chunk_len = chunk_end - chunk_start + 1
            if chunk_len % 2 == 1:
                chunk_end -= 1
            if chunk_end < chunk_start:
                continue
            
            self.canduvfits.snippet(chunk_start, chunk_end)
            
            datasnippet = craco_cand.DataSnippet(
                cracoplan=self.canduvfits.dataplan,
                uvsource=self.canduvfits.datauvsource,
                pcbmask=None,
            )
            
            data = self.canduvfits.data.copy()
            
            # Apply flags and calibration
            if flagchan_str:
                data = datasnippet.flag_chan(data, strrange(flagchan_str))
            if cal_file is not None:
                data = datasnippet.calibrate(data, str(cal_file))
            
            data = datasnippet.dedisperse(data, dm=dm)
            chunk_imgs = datasnippet.image_data(data, plan=self.plan).astype(np.float32)
            imgcube_list.append(chunk_imgs)
            
            if verbose:
                print(f"  Chunk {chunk_start}–{chunk_end}: {chunk_imgs.shape[0]} images")
            
            del data, chunk_imgs
        
        imgcube = np.concatenate(imgcube_list, axis=0)
        del imgcube_list
        
        if verbose:
            print(f"\nImage cube: {imgcube.shape} (nt, ny, nx)")
        
        return imgcube
    
    def summary(self) -> str:
        """Return a summary of the imaging parameters."""
        if self.plan is None:
            return "Imaging plan not initialized. Call setup_plan() first."
        
        lines = [
            f"Imaging plan: {self.npix}×{self.npix} pixels, FOV={self.fov}",
            f"  Beam: {self.synth_beam_maj.arcsec:.1f}\" × {self.synth_beam_min.arcsec:.1f}\"",
            f"  Pixel scale: {self.pixel_scale.arcsec:.2f}\"/pix",
            f"  Beam FWHM: {self.beam_maj_pix:.1f} × {self.beam_min_pix:.1f} pixels",
        ]
        return "\n".join(lines)


# =============================================================================
# VARIABILITY MAPPER
# =============================================================================

class VariabilityMapper:
    """
    Compute bandpass-filtered variability maps from image cubes.
    
    The variability map highlights pixels with flux variations in the IPS
    frequency band, making scintillating sources stand out from the background.
    
    Parameters:
        hp_cutoff: High-pass filter cutoff in Hz
        lp_cutoff: Low-pass filter cutoff in Hz
        fs: Sampling frequency in Hz
        filter_order: Butterworth filter order (default: 2)
        
    Example:
        >>> mapper = VariabilityMapper(0.1, 4.0, 578.7)
        >>> var_image = mapper.compute(imgcube)
        >>> print(f"Max variability: {var_image.max():.2e}")
    """
    
    def __init__(
        self,
        hp_cutoff: float,
        lp_cutoff: float,
        fs: float,
        filter_order: int = 2
    ):
        self.hp_cutoff = hp_cutoff
        self.lp_cutoff = lp_cutoff
        self.fs = fs
        self.filter_order = filter_order
        
        # Validate
        if not (0 < hp_cutoff < lp_cutoff < 0.5 * fs):
            raise ValueError(
                f"Invalid filter band: hp={hp_cutoff}, lp={lp_cutoff}, nyq={0.5*fs}"
            )
        
        # Pre-compute filter coefficients
        self.sos = butter(
            filter_order, [hp_cutoff, lp_cutoff],
            btype="bandpass", fs=fs, output="sos"
        )
    
    def compute(
        self,
        cube: np.ndarray,
        block_size: int = 8
    ) -> np.ndarray:
        """
        Compute the IPS variability map.
        
        Parameters:
            cube: Image cube with shape (nt, ny, nx)
            block_size: Row block size for memory efficiency (default: 8)
            
        Returns:
            Variability map with shape (ny, nx)
        """
        cube = np.asarray(cube, dtype=np.float64)
        nt, ny, nx = cube.shape
        
        var = np.zeros((ny, nx), dtype=np.float32)
        
        # Process in row blocks for memory efficiency
        for y0 in range(0, ny, block_size):
            y1 = min(y0 + block_size, ny)
            block = cube[:, y0:y1, :].reshape(nt, -1)
            
            # Handle NaNs by replacing with column median
            if np.isnan(block).any():
                col_med = np.nanmedian(block, axis=0)
                nan_mask = np.isnan(block)
                block = np.where(nan_mask, col_med, block)
            
            filtered = sosfiltfilt(self.sos, block, axis=0)
            var[y0:y1, :] = filtered.std(axis=0).reshape(y1 - y0, nx)
        
        return var
    
    def compute_statistics(self, cube: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Compute multiple image statistics.
        
        Parameters:
            cube: Image cube with shape (nt, ny, nx)
            
        Returns:
            Dictionary with 'mean', 'std', 'variability' arrays
        """
        return {
            'mean': np.nanmean(cube, axis=0).astype(np.float32),
            'std': np.nanstd(cube, axis=0).astype(np.float32),
            'variability': self.compute(cube),
        }
    
    def plot_diagnostics(
        self,
        cube: np.ndarray,
        wcs: Optional[Any] = None,
        save_path: Optional[Union[str, Path]] = None,
        figsize: Tuple[float, float] = (15, 5)
    ) -> plt.Figure:
        """
        Create diagnostic plot with mean, stddev, and variability images.
        
        Parameters:
            cube: Image cube
            wcs: WCS object for coordinate axes (optional)
            save_path: Path to save figure (optional)
            figsize: Figure size (default: (15, 5))
            
        Returns:
            matplotlib Figure object
        """
        stats = self.compute_statistics(cube)
        
        subplot_kw = {'projection': wcs} if wcs is not None else {}
        fig, axs = plt.subplots(1, 3, figsize=figsize, subplot_kw=subplot_kw)
        
        im0 = axs[0].imshow(stats['mean'], origin='lower')
        axs[0].set_title("Mean Image")
        plt.colorbar(im0, ax=axs[0], fraction=0.046)
        
        im1 = axs[1].imshow(np.log10(stats['std'] + 1e-12), origin='lower')
        axs[1].set_title("log₁₀(StdDev)")
        plt.colorbar(im1, ax=axs[1], fraction=0.046)
        
        im2 = axs[2].imshow(stats['variability'], origin='lower', cmap='viridis')
        axs[2].set_title(f'IPS Variability ({self.hp_cutoff}–{self.lp_cutoff} Hz)')
        plt.colorbar(im2, ax=axs[2], fraction=0.046)
        
        for ax in axs:
            if wcs is not None:
                ax.set_xlabel("RA")
                ax.set_ylabel("Dec")
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        
        return fig


# =============================================================================
# SOURCE FINDER
# =============================================================================

class SourceFinder:
    """
    Find sources in variability maps using PyBDSF.
    
    Uses the Python Blob Detector and Source Finder (PyBDSF) to automatically
    detect sources in the variability map and extract their properties.
    
    Parameters:
        var_image: 2D variability map
        wcs: WCS object for coordinate transformation
        beam_maj: Major axis of synthesized beam (astropy Angle)
        beam_min: Minor axis of synthesized beam (astropy Angle)
        center_freq_hz: Center frequency in Hz (optional)
        
    Example:
        >>> finder = SourceFinder(var_image, imager.wcs, imager.synth_beam_maj, imager.synth_beam_min)
        >>> sources = finder.find_sources(thresh_pix=6.0, thresh_isl=4.0)
        >>> print(f"Found {len(sources)} sources")
    """
    
    def __init__(
        self,
        var_image: np.ndarray,
        wcs: Any,
        beam_maj: Any,
        beam_min: Any,
        center_freq_hz: Optional[float] = None
    ):
        self.var_image = var_image
        self.wcs = wcs
        self.beam_maj = beam_maj
        self.beam_min = beam_min
        self.center_freq_hz = center_freq_hz or 1e9  # Default 1 GHz
        
        self._tmp_fits_path = None
        self._bdsf_img = None
    
    def find_sources(
        self,
        thresh_pix: float = 6.0,
        thresh_isl: float = 4.0,
        rms_box: Optional[Tuple[int, int]] = None,
        beam_pa: float = 0.0,
        verbose: bool = True
    ) -> List[SourceInfo]:
        """
        Find sources in the variability map using PyBDSF.
        
        Parameters:
            thresh_pix: Peak pixel threshold in sigma (default: 6.0)
            thresh_isl: Island threshold in sigma (default: 4.0)
            rms_box: RMS box size (y, x). If None, calculated dynamically from image size.
                     Default: (max(ny//4, 30), max(nx//16, 5))
            beam_pa: Beam position angle in degrees (default: 0.0)
            verbose: Print progress messages (default: True)
            
        Returns:
            List of SourceInfo objects
        """
        # Calculate dynamic RMS box if not provided
        if rms_box is None:
            ny, nx = self.var_image.shape
            rms_box = (max(ny // 4, 30), max(nx // 16, 5))
            if verbose:
                print(f"Using dynamic RMS box: {rms_box}")

        import bdsf
        
        # Write temporary FITS file
        header = self.wcs.to_header()
        header["BUNIT"] = "arb"
        
        with tempfile.NamedTemporaryFile(suffix=".fits", delete=False) as tmp:
            self._tmp_fits_path = tmp.name
            fits.writeto(self._tmp_fits_path, self.var_image.astype(np.float32), 
                        header, overwrite=True)
        
        try:
            if verbose:
                print(f"Running PyBDSF (thresh_pix={thresh_pix}σ, thresh_isl={thresh_isl}σ)")
            
            self._bdsf_img = bdsf.process_image(
                self._tmp_fits_path,
                thresh_pix=thresh_pix,
                thresh_isl=thresh_isl,
                rms_box=rms_box,
                frequency=self.center_freq_hz,
                beam=(self.beam_maj.deg, self.beam_min.deg, beam_pa),
                quiet=True,
            )
            
            n_sources = int(self._bdsf_img.nsrc)
            if verbose:
                print(f"Found {n_sources} sources")
            
            sources = []
            for src in getattr(self._bdsf_img, "sources", []):
                ra, dec = map(float, src.posn_sky_centroid)
                px, py = self.wcs.world_to_pixel_values(ra, dec)
                
                # Format coordinates
                coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
                
                source = SourceInfo(
                    id=int(src.source_id),
                    x=float(px), y=float(py),
                    xi=int(np.clip(np.round(px), 0, self.var_image.shape[1] - 1)),
                    yi=int(np.clip(np.round(py), 0, self.var_image.shape[0] - 1)),
                    ra=ra, dec=dec,
                    ra_hms=coord.ra.to_string(unit=u.hourangle, precision=2),
                    dec_dms=coord.dec.to_string(unit=u.deg, precision=2),
                    peak_flux=float(getattr(src, "peak_flux_centroid", np.nan)),
                    total_flux=float(getattr(src, "total_flux", np.nan)),
                )
                sources.append(source)
            
            return sources
            
        except Exception as e:
            if verbose:
                print(f"PyBDSF failed: {e}")
            return []
        
        finally:
            if self._tmp_fits_path and os.path.exists(self._tmp_fits_path):
                os.remove(self._tmp_fits_path)
    
    def add_background_refs(
        self,
        sources: List[SourceInfo],
        beam_fwhm_pix: float,
        n_refs: int = 4,
        sep_fwhm: float = 4.0,
        patch_size: int = 5,
        verbose: bool = True
    ) -> List[SourceInfo]:
        """
        Add background reference pixels to each source.
        
        Parameters:
            sources: List of SourceInfo objects
            beam_fwhm_pix: Beam FWHM in pixels
            n_refs: Number of reference pixels per source (default: 4)
            sep_fwhm: Separation in beam FWHM units (default: 4.0)
            patch_size: Patch size for local RMS scoring (default: 5)
            verbose: Print progress (default: True)
            
        Returns:
            Sources with bg_refs populated
        """
        if verbose:
            print(f"Selecting {n_refs} background refs per source (separation: {sep_fwhm}×beam FWHM)")
        
        for src in sources:
            refs = pick_background_refs(
                self.var_image, src.x, src.y, beam_fwhm_pix,
                n_refs=n_refs, sep_fwhm=sep_fwhm, patch=patch_size
            )
            src.bg_refs = refs
            if verbose:
                print(f"  Source {src.id}: {len(refs)} refs")
        
        if verbose:
            total = sum(len(s.bg_refs) for s in sources)
            print(f"\nTotal: {total} background pixels")
        
        return sources
    
    def to_dataframe(self, sources: List[SourceInfo]) -> pd.DataFrame:
        """
        Convert source list to pandas DataFrame.
        
        Parameters:
            sources: List of SourceInfo objects
            
        Returns:
            DataFrame with source properties
        """
        return pd.DataFrame([s.to_dict() for s in sources])
    
    def save_catalog(
        self,
        sources: List[SourceInfo],
        output_path: Union[str, Path],
        format: str = "csv"
    ) -> Path:
        """
        Save source catalog to file.
        
        Parameters:
            sources: List of SourceInfo objects
            output_path: Output file path
            format: Output format ('csv' or 'json')
            
        Returns:
            Path to saved file
        """
        output_path = Path(output_path)
        df = self.to_dataframe(sources)
        
        if format.lower() == "csv":
            df.to_csv(output_path, index=False)
        elif format.lower() == "json":
            with open(output_path, "w") as f:
                json.dump([s.to_dict() for s in sources], f, indent=2)
        else:
            raise ValueError(f"Unknown format: {format}")
        
        return output_path
    
    def plot_sources(
        self,
        sources: List[SourceInfo],
        wcs: Optional[Any] = None,
        save_path: Optional[Union[str, Path]] = None,
        figsize: Tuple[float, float] = (10, 10),
        show_refs: bool = True
    ) -> plt.Figure:
        """
        Plot variability map with source markers.
        
        Parameters:
            sources: List of SourceInfo objects
            wcs: WCS object for coordinate axes (default: self.wcs)
            save_path: Path to save figure (optional)
            figsize: Figure size (default: (10, 10))
            show_refs: Show background reference pixels (default: True)
            
        Returns:
            matplotlib Figure object
        """
        wcs = wcs or self.wcs
        subplot_kw = {"projection": wcs} if wcs is not None else {}
        
        fig, ax = plt.subplots(figsize=figsize, subplot_kw=subplot_kw)
        im = ax.imshow(self.var_image, origin="lower", cmap="viridis")
        
        for src in sources:
            x, y = src.x, src.y
            
            # Source marker
            ax.scatter(x, y, marker="o", s=400, facecolors="none", edgecolors="white",
                       linewidths=2, transform=ax.get_transform("pixel"))
            ax.text(x + 3, y + 3, f"S{src.id}", color="white", fontsize=9, fontweight="bold",
                    transform=ax.get_transform("pixel"))
            
            # Background refs
            if show_refs:
                for rx, ry in src.bg_refs:
                    ax.scatter(rx, ry, marker="x", s=60, c="cyan", linewidths=1.2,
                               transform=ax.get_transform("pixel"))
        
        # Legend
        if sources:
            n_refs = sum(len(s.bg_refs) for s in sources)
            ax.scatter([], [], marker="o", s=150, facecolors="none", edgecolors="white",
                       linewidths=2, label=f"Sources ({len(sources)})")
            if show_refs and n_refs > 0:
                ax.scatter([], [], marker="x", s=60, c="cyan", linewidths=1.2,
                           label=f"Background refs ({n_refs})")
            ax.legend(loc="upper right")
        
        ax.set_title("IPS Variability Map")
        if wcs is not None:
            ax.coords[0].set_axislabel("RA")
            ax.coords[1].set_axislabel("Dec")
        
        plt.colorbar(im, ax=ax, shrink=0.8, label="Variability (σ)")
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        
        return fig


# =============================================================================
# TIMESERIES ANALYZER
# =============================================================================

class TimeseriesAnalyzer:
    """
    Extract and analyze source lightcurves and power spectra.
    
    Provides methods to extract timeseries from image cubes, apply bandpass
    filtering, compute power spectral densities, and generate diagnostic plots.
    
    Parameters:
        imgcube: Image cube with shape (nt, ny, nx)
        dt: Sample interval in seconds
        hp_cutoff: High-pass filter cutoff in Hz
        lp_cutoff: Low-pass filter cutoff in Hz
        filter_order: Butterworth filter order (default: 2)
        
    Example:
        >>> analyzer = TimeseriesAnalyzer(imgcube, 0.001728, 0.1, 4.0)
        >>> ts = analyzer.extract_timeseries(128, 128)
        >>> filtered = analyzer.bandpass_filter(ts)
        >>> f, psd = analyzer.compute_psd(ts)
    """
    
    def __init__(
        self,
        imgcube: np.ndarray,
        dt: float,
        hp_cutoff: float,
        lp_cutoff: float,
        filter_order: int = 2
    ):
        self.imgcube = imgcube
        self.dt = dt
        self.fs = 1.0 / dt
        self.hp_cutoff = hp_cutoff
        self.lp_cutoff = lp_cutoff
        self.filter_order = filter_order
        
        self.nt, self.ny, self.nx = imgcube.shape
        self.time_s = np.arange(self.nt) * dt
        
        # Pre-compute filter coefficients
        self.sos = butter(
            filter_order, [hp_cutoff, lp_cutoff],
            btype="bandpass", fs=self.fs, output="sos"
        )
    
    def extract_timeseries(self, x: int, y: int) -> np.ndarray:
        """
        Extract timeseries at a pixel location.
        
        Parameters:
            x, y: Pixel coordinates
            
        Returns:
            1D array of flux values
        """
        return self.imgcube[:, y, x].astype(np.float64)
    
    def bandpass_filter(self, ts: np.ndarray) -> np.ndarray:
        """
        Apply bandpass filter to timeseries.
        
        Parameters:
            ts: 1D or 2D array (time along axis 0)
            
        Returns:
            Filtered timeseries
        """
        return sosfiltfilt(self.sos, ts, axis=0)
    
    def compute_psd(
        self,
        ts: np.ndarray,
        nperseg: Optional[int] = None,
        detrend: str = "linear"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute power spectral density using Welch's method.
        
        Parameters:
            ts: 1D timeseries
            nperseg: Samples per segment (default: min(256, nt//4))
            detrend: Detrending method ('linear', 'constant', or False)
            
        Returns:
            (frequencies, psd) tuple
        """
        if nperseg is None:
            nperseg = min(256, len(ts) // 4)
        
        return welch(ts, fs=self.fs, nperseg=nperseg, detrend=detrend)
    
    def compute_ips_rms_from_psd(
        self,
        ts: np.ndarray,
        nperseg: Optional[int] = None,
    ) -> float:
        """
        Compute the RMS of the IPS-band signal using Parseval's theorem.
        
        Integrates the PSD over the IPS bandpass frequency range [hp_cutoff, lp_cutoff]
        to obtain the variance, then returns the square root (RMS). This is more
        accurate than computing std of the bandpassed timeseries because it avoids
        filter edge effects and ringing.
        
        Parameters:
            ts: 1D timeseries array
            nperseg: Samples per PSD segment (default: min(256, len(ts)//4))
            
        Returns:
            RMS of the signal in the IPS frequency band
        """
        f, psd = self.compute_psd(ts, nperseg=nperseg)
        
        # Select frequencies within the IPS bandpass
        band_mask = (f >= self.hp_cutoff) & (f <= self.lp_cutoff)
        if not band_mask.any():
            return 0.0
        
        # Integrate PSD over the bandpass: variance = sum(PSD * df)
        df = f[1] - f[0]  # frequency resolution
        variance = np.sum(psd[band_mask]) * df
        
        return float(np.sqrt(variance))
    
    def analyze_source(
        self,
        xi: int,
        yi: int,
        bg_refs: Optional[List[Tuple[int, int]]] = None
    ) -> Dict[str, Any]:
        """
        Perform full timeseries analysis for a source.
        
        Parameters:
            xi, yi: Source pixel coordinates
            bg_refs: List of (x, y) tuples for background references
            
        Returns:
            Dictionary with:
                - time_s: Time array
                - raw: Raw source timeseries
                - filtered: Bandpassed timeseries
                - psd_freq: PSD frequencies
                - psd_power: PSD values
                - noise_raw: Background reference timeseries (if bg_refs provided)
                - noise_filtered: Filtered background timeseries
                - noise_psds: Background PSDs
        """
        results = {
            'time_s': self.time_s.copy(),
        }
        
        # Source timeseries
        src_ts = self.extract_timeseries(xi, yi)
        results['raw'] = src_ts
        results['filtered'] = self.bandpass_filter(src_ts)
        
        # PSD
        f, psd = self.compute_psd(src_ts)
        results['psd_freq'] = f
        results['psd_power'] = psd
        
        # Background references
        if bg_refs:
            noise_raw = [self.extract_timeseries(rx, ry) for rx, ry in bg_refs]
            noise_filtered = [self.bandpass_filter(ts) for ts in noise_raw]
            noise_psds = [self.compute_psd(ts) for ts in noise_raw]
            
            results['noise_raw'] = noise_raw
            results['noise_filtered'] = noise_filtered
            results['noise_psds'] = noise_psds
            results['bg_refs'] = bg_refs
        
        return results
    
    def plot_raw_lightcurve(
        self,
        source: SourceInfo,
        analysis: Optional[Dict[str, Any]] = None,
        save_path: Optional[Union[str, Path]] = None,
        figsize: Tuple[float, float] = (12, 3)
    ) -> plt.Figure:
        """
        Plot raw (unfiltered) lightcurve for a source.
        
        Parameters:
            source: SourceInfo object
            analysis: Pre-computed analysis results (optional)
            save_path: Path to save figure (optional)
            figsize: Figure size (default: (12, 3))
            
        Returns:
            matplotlib Figure object
        """
        if analysis is None:
            analysis = self.analyze_source(source.xi, source.yi, source.bg_refs)
        
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(analysis['time_s'], analysis['raw'], 'b-', lw=0.8, label=f"Source {source.id}")
        
        if 'noise_raw' in analysis:
            colors = plt.cm.Set2(np.linspace(0, 1, len(analysis['noise_raw'])))
            for i, (ts, (rx, ry)) in enumerate(zip(analysis['noise_raw'], analysis['bg_refs'])):
                ax.plot(analysis['time_s'], ts, '-', lw=0.5, alpha=0.5, 
                        color=colors[i], label=f"Ref ({rx},{ry})")
        
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Flux")
        ax.set_title(f"Source {source.id}: ({source.ra_hms}, {source.dec_dms})")
        ax.legend(loc="upper right", fontsize=7, ncol=3)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        
        return fig
    
    def plot_filtered_lightcurve(
        self,
        source: SourceInfo,
        analysis: Optional[Dict[str, Any]] = None,
        save_path: Optional[Union[str, Path]] = None,
        figsize: Tuple[float, float] = (12, 3)
    ) -> plt.Figure:
        """
        Plot bandpassed lightcurve for a source.
        
        Parameters:
            source: SourceInfo object
            analysis: Pre-computed analysis results (optional)
            save_path: Path to save figure (optional)
            figsize: Figure size (default: (12, 3))
            
        Returns:
            matplotlib Figure object
        """
        if analysis is None:
            analysis = self.analyze_source(source.xi, source.yi, source.bg_refs)
        
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(analysis['time_s'], analysis['filtered'], 'b-', lw=0.8, label=f"Source {source.id}")
        
        if 'noise_filtered' in analysis:
            colors = plt.cm.Set2(np.linspace(0, 1, len(analysis['noise_filtered'])))
            for i, (ts, (rx, ry)) in enumerate(zip(analysis['noise_filtered'], analysis['bg_refs'])):
                ax.plot(analysis['time_s'], ts, '-', lw=0.5, alpha=0.5,
                        color=colors[i], label=f"Ref ({rx},{ry})")
        
        ax.axhline(0, color='gray', ls='--', lw=0.8, alpha=0.5)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Flux (filtered)")
        ax.set_title(f"Source {source.id} – Bandpassed {self.hp_cutoff}–{self.lp_cutoff} Hz")
        ax.legend(loc="upper right", fontsize=7, ncol=3)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        
        return fig
    
    def plot_psd(
        self,
        source: SourceInfo,
        analysis: Optional[Dict[str, Any]] = None,
        save_path: Optional[Union[str, Path]] = None,
        figsize: Tuple[float, float] = (10, 5)
    ) -> plt.Figure:
        """
        Plot power spectral density for a source.
        
        Parameters:
            source: SourceInfo object
            analysis: Pre-computed analysis results (optional)
            save_path: Path to save figure (optional)
            figsize: Figure size (default: (10, 5))
            
        Returns:
            matplotlib Figure object
        """
        if analysis is None:
            analysis = self.analyze_source(source.xi, source.yi, source.bg_refs)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        f = analysis['psd_freq']
        ax.loglog(f[1:], analysis['psd_power'][1:], 'b-', lw=1.5, label=f"Source {source.id}")
        
        if 'noise_psds' in analysis:
            colors = plt.cm.Set2(np.linspace(0, 1, len(analysis['noise_psds'])))
            for i, ((_, psd), (rx, ry)) in enumerate(zip(analysis['noise_psds'], analysis['bg_refs'])):
                ax.loglog(f[1:], psd[1:], '-', lw=1.0, alpha=0.6,
                          color=colors[i], label=f"Ref ({rx},{ry})")
        
        ax.axvspan(self.hp_cutoff, self.lp_cutoff, alpha=0.15, color='green', label="IPS band")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Power Spectral Density")
        ax.set_title(f"Source {source.id} – PSD (RA={source.ra:.4f}°, Dec={source.dec:.4f}°)")
        ax.legend(loc="upper right", fontsize=8, ncol=2)
        ax.grid(True, alpha=0.3, which="both")
        ax.set_xlim([f[1], f[-1]])
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        
        return fig
    
    def plot_all(
        self,
        source: SourceInfo,
        output_dir: Optional[Union[str, Path]] = None,
        prefix: Optional[str] = None
    ) -> Dict[str, plt.Figure]:
        """
        Generate all diagnostic plots for a source.
        
        Parameters:
            source: SourceInfo object
            output_dir: Directory to save plots (optional)
            prefix: Filename prefix (default: "source_{id}")
            
        Returns:
            Dictionary of Figure objects
        """
        analysis = self.analyze_source(source.xi, source.yi, source.bg_refs)
        
        if prefix is None:
            prefix = f"source_{source.id}"
        
        save_kwargs = {}
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        
        figs = {}
        
        save_path = output_dir / f"{prefix}_raw.png" if output_dir else None
        figs['raw'] = self.plot_raw_lightcurve(source, analysis, save_path)
        
        save_path = output_dir / f"{prefix}_filtered.png" if output_dir else None
        figs['filtered'] = self.plot_filtered_lightcurve(source, analysis, save_path)
        
        save_path = output_dir / f"{prefix}_psd.png" if output_dir else None
        figs['psd'] = self.plot_psd(source, analysis, save_path)
        
        return figs


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def run_ips_pipeline(
    uvfits_path: Union[str, Path],
    output_dir: Union[str, Path] = "ips_output",
    cal_file: Optional[Union[str, Path]] = None,
    tstart: int = 0,
    tend: int = 2100,
    npix: int = 256,
    fov: str = "1.1deg",
    thresh_pix: float = 6.0,
    thresh_isl: float = 4.0,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Run the complete IPS detection pipeline.
    
    This is a convenience function that runs all pipeline steps with
    sensible defaults. For more control, use the individual classes.
    
    Parameters:
        uvfits_path: Path to UVFITS file
        output_dir: Output directory
        cal_file: Calibration file (optional)
        tstart, tend: Time range to process
        npix: Image size (default: 256)
        fov: Field of view (default: "1.1deg")
        thresh_pix: PyBDSF peak threshold (default: 6.0)
        thresh_isl: PyBDSF island threshold (default: 4.0)
        verbose: Print progress (default: True)
        
    Returns:
        Dictionary with pipeline results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    # Load data
    if verbose:
        print("=" * 60)
        print("Step 1: Loading UVFITS")
        print("=" * 60)
    
    loader = UVFITSLoader(uvfits_path)
    if verbose:
        print(loader.summary())
    
    tstart, tend = loader.normalize_time_range(tstart, tend)
    results['loader'] = loader
    
    # Calculate IPS filter band
    if verbose:
        print("\n" + "=" * 60)
        print("Step 2: Computing IPS Filter Band")
        print("=" * 60)
    
    nt_est = tend - tstart + 1
    T_obs = nt_est * loader.dt
    t_mid = loader.t_start + (T_obs / 2) * u.s
    
    ips_calc = IPSFilterCalculator(loader.ra_deg, loader.dec_deg, t_mid, loader.dt)
    filter_params = ips_calc.compute(nt_est)
    
    if verbose:
        print(f"Solar elongation: {filter_params.elong_deg:.1f}°")
        print(f"Observation: {filter_params.T:.1f} s ({nt_est} samples)")
        print(f"Bandpass: {filter_params.hp_hz:.3f} – {filter_params.lp_hz:.2f} Hz")
    
    results['filter_params'] = filter_params
    
    # RFI flagging
    if verbose:
        print("\n" + "=" * 60)
        print("Step 3: RFI Flagging")
        print("=" * 60)
    
    flagger = RFIFlagger(loader.canduvfits, loader.nchan, loader.freqs_mhz)
    rfi_result = flagger.compute_flags(tstart, tend, verbose=verbose)
    
    flagger.save_flags(rfi_result, output_dir / "rfi_flags")
    fig = flagger.plot_flags(rfi_result, output_dir / "rfi_flags" / "rfi_flagging.png")
    plt.close(fig)
    
    results['rfi_flags'] = rfi_result
    
    # Generate image cube
    if verbose:
        print("\n" + "=" * 60)
        print("Step 4: Generating Image Cube")
        print("=" * 60)
    
    imager = IPSImager(loader.canduvfits, npix=npix, fov=fov)
    imager.setup_plan((tstart + tend) // 2)
    
    if verbose:
        print(imager.summary())
    
    imgcube = imager.generate_cube(
        tstart, tend,
        flagchan_str=rfi_result.flagchan_str,
        cal_file=cal_file,
        verbose=verbose
    )
    
    results['imager'] = imager
    results['imgcube'] = imgcube
    
    # Compute variability map
    if verbose:
        print("\n" + "=" * 60)
        print("Step 5: Computing Variability Map")
        print("=" * 60)
    
    var_mapper = VariabilityMapper(
        filter_params.hp_hz, filter_params.lp_hz, loader.fs
    )
    var_image = var_mapper.compute(imgcube)
    
    if verbose:
        print(f"Variability map: median = {np.median(var_image):.2e}, max = {np.max(var_image):.2e}")
    
    fig = var_mapper.plot_diagnostics(imgcube, imager.wcs, output_dir / "diagnostic_images.png")
    plt.close(fig)
    
    results['var_image'] = var_image
    
    # Find sources
    if verbose:
        print("\n" + "=" * 60)
        print("Step 6: Source Finding")
        print("=" * 60)
    
    finder = SourceFinder(
        var_image, imager.wcs, imager.synth_beam_maj, imager.synth_beam_min,
        loader.center_freq_hz
    )
    sources = finder.find_sources(thresh_pix=thresh_pix, thresh_isl=thresh_isl, verbose=verbose)
    
    if sources:
        sources = finder.add_background_refs(sources, imager.beam_maj_pix, verbose=verbose)
        finder.save_catalog(sources, output_dir / "ips_sources.csv")
        fig = finder.plot_sources(sources, save_path=output_dir / "variability_map.png")
        plt.close(fig)
    
    results['sources'] = sources
    
    # Analyze sources
    if sources:
        if verbose:
            print("\n" + "=" * 60)
            print("Step 7: Timeseries Analysis")
            print("=" * 60)
        
        analyzer = TimeseriesAnalyzer(
            imgcube, loader.dt, filter_params.hp_hz, filter_params.lp_hz
        )
        
        plots_dir = output_dir / "source_plots"
        plots_dir.mkdir(exist_ok=True)
        
        for src in sources:
            if verbose:
                print(f"  Analyzing source {src.id}...")
            figs = analyzer.plot_all(src, plots_dir)
            for fig in figs.values():
                plt.close(fig)
        
        results['analyzer'] = analyzer
    
    if verbose:
        print("\n" + "=" * 60)
        print("Pipeline Complete!")
        print("=" * 60)
        print(f"Output directory: {output_dir}")
        print(f"Sources found: {len(sources)}")
    
    return results


# =============================================================================
# MODULE EXPORTS
# =============================================================================

__all__ = [
    # Helper functions
    'chans_to_strrange',
    'strrange_to_chans',
    'compute_per_channel_metric',
    'pick_background_refs',
    'butterworth_bandpass',
    
    # Data classes
    'IPSFilterParams',
    'RFIFlagResult',
    'SourceInfo',
    
    # Main classes
    'UVFITSLoader',
    'IPSFilterCalculator',
    'RFIFlagger',
    'IPSImager',
    'VariabilityMapper',
    'SourceFinder',
    'TimeseriesAnalyzer',
    
    # Convenience functions
    'run_ips_pipeline',
]
