#!/usr/bin/env python3
"""
CRACO IPS Pipeline Runner
==========================

A comprehensive, configurable pipeline for detecting and characterizing
Interplanetary Scintillation (IPS) in CRACO radio interferometry data.

This script provides a complete workflow from raw UVFITS data to source
catalogs, timeseries, and diagnostic plots.

Usage:
    # Minimal: auto-detects calibration file and processes full data range
    python run_craco_ips.py --uvfits SB080311/b10.uvfits

    # Specify calibration file explicitly
    python run_craco_ips.py --uvfits SB080311/b10.uvfits --cal SB080311/b10.aver.4pol.smooth.npy

    # Custom output directory
    python run_craco_ips.py --uvfits SB080311/b10.uvfits -o results/

    # Process a specific time range (sample indices)
    python run_craco_ips.py --uvfits SB080311/b10.uvfits --tstart 0 --tend 1000

    # Skip RFI detection by providing pre-computed flags
    python run_craco_ips.py --uvfits SB080311/b10.uvfits --rfi-flags rfi_flags/flagchan.strrange.txt

    # Override IPS bandpass filter cutoffs (Hz)
    python run_craco_ips.py --uvfits SB080311/b10.uvfits --hp 0.2 --lp 3.0

    # Suppress progress output
    python run_craco_ips.py --uvfits SB080311/b10.uvfits --quiet

    # All options combined
    python run_craco_ips.py --uvfits SB080311/b10.uvfits \
        --cal SB080311/b10.aver.4pol.smooth.npy \
        --rfi-flags rfi_flags/flagchan.strrange.txt \
        --output ips_output/ \
        --tstart 0 --tend 2000 \
        --hp 0.15 --lp 4.0 \
        --quiet

    # Load all parameters from a YAML configuration file
    python run_craco_ips.py config.yaml

Author: Joshua Searle Fan
"""

import sys
import json
import argparse
import warnings
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, FancyBboxPatch

import astropy.units as u
from astropy.time import Time

# Import the CRACO IPS library functions
from CRACO_IPS_Funcs import (
    UVFITSLoader,
    IPSFilterCalculator,
    RFIFlagger,
    IPSImager,
    VariabilityMapper,
    SourceFinder,
    TimeseriesAnalyzer,
    SourceInfo,
    RFIFlagResult,
    IPSFilterParams,
    strrange_to_chans,
)

warnings.filterwarnings("ignore", category=UserWarning)


# =============================================================================
# CONFIGURATION DATACLASS
# =============================================================================

@dataclass
class PipelineConfig:
    """
    Configuration for the CRACO IPS Pipeline.
    
    Most parameters are hardcoded or auto-detected from input data.
    Only truly tunable parameters are exposed here.
    
    Hardcoded defaults (set in pipeline methods):
    - Imaging: npix=256, fov=1.1deg, chunk_size=300, dm=0.0, filter_order=2
    - RFI: n_samples=6, nt_per_sample=200, baseline_width=45, iqrm_radius=15,
           iqrm_thresh=4.5, dilate=1, edge_flag_frac=0.02
    - Source finding: thresh_pix=6.0, thresh_isl=4.0, rms_box=auto
    - Background refs: n_refs=4, sep_fwhm=4.0, patch_size=5
    - PSD: nperseg_full=256, nperseg_smooth=64
    - Plot DPI: 150
    
    Auto-detected:
    - cal_file: Found automatically from uvfits directory (*.smooth.npy)
    - tstart/tend: Uses full available data range from UVFITS
    """
    # --- Required Input ---
    uvfits_path: str = ""
    
    # --- Optional Overrides ---
    cal_file: Optional[str] = None           # Override auto-detected calibration file
    rfi_flag_file: Optional[str] = None      # Use pre-computed RFI flags (skip detection)
    output_dir: str = "ips_output"
    
    # --- IPS Filter Overrides (optional, auto-calculated from solar elongation) ---
    hp_cutoff_override: Optional[float] = None  # Override high-pass cutoff (Hz)
    lp_cutoff_override: Optional[float] = None  # Override low-pass cutoff (Hz)
    
    # --- Processing Range Override (optional, defaults to full data range) ---
    tstart: Optional[int] = None
    tend: Optional[int] = None
    
    # --- Misc ---
    verbose: bool = True
    
    def validate(self) -> None:
        """Validate configuration parameters."""
        if not self.uvfits_path:
            raise ValueError("uvfits_path is required")
        if not Path(self.uvfits_path).exists():
            raise FileNotFoundError(f"UVFITS file not found: {self.uvfits_path}")
        if self.cal_file and not Path(self.cal_file).exists():
            raise FileNotFoundError(f"Calibration file not found: {self.cal_file}")
        if self.rfi_flag_file and not Path(self.rfi_flag_file).exists():
            raise FileNotFoundError(f"RFI flag file not found: {self.rfi_flag_file}")
    
    def auto_detect_cal(self) -> None:
        """Auto-detect calibration file from the UVFITS directory.
        
        Looks for *.smooth.npy files matching the beam name pattern
        in the same directory as the UVFITS file.
        """
        if self.cal_file is not None:
            return  # User specified cal file, don't override
        
        uvfits_dir = Path(self.uvfits_path).parent
        uvfits_stem = Path(self.uvfits_path).stem  # e.g. 'b10'
        
        # Try to find matching smooth.npy (e.g. b10.aver.4pol.smooth.npy)
        candidates = sorted(uvfits_dir.glob(f"{uvfits_stem}*.smooth.npy"))
        if candidates:
            self.cal_file = str(candidates[0])
            return
        
        # Fallback: any smooth.npy in the same directory
        candidates = sorted(uvfits_dir.glob("*.smooth.npy"))
        if len(candidates) == 1:
            self.cal_file = str(candidates[0])
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'PipelineConfig':
        """Load configuration from YAML file."""
        import yaml
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        return cls(**data)


# =============================================================================
# PIPELINE RESULTS DATACLASS
# =============================================================================

@dataclass
class PipelineResults:
    """Container for all pipeline results and metadata."""
    
    # --- Observation Metadata ---
    uvfits_name: str = ""
    uvfits_path: str = ""
    observation_start: str = ""
    phase_center_ra: float = 0.0
    phase_center_dec: float = 0.0
    phase_center_str: str = ""
    
    # --- Timing Info ---
    dt_seconds: float = 0.0
    fs_hz: float = 0.0
    tstart: int = 0
    tend: int = 0
    n_samples: int = 0
    duration_seconds: float = 0.0
    
    # --- Frequency Info ---
    fmin_mhz: float = 0.0
    fmax_mhz: float = 0.0
    center_freq_mhz: float = 0.0
    nchan: int = 0
    
    # --- Solar Elongation & Filter ---
    solar_elongation_deg: float = 0.0
    hp_cutoff_hz: float = 0.0
    lp_cutoff_hz: float = 0.0
    filter_order: int = 2
    
    # --- RFI Info ---
    n_flagged_channels: int = 0
    flag_fraction: float = 0.0
    flagchan_str: str = ""
    
    # --- Imaging Info ---
    npix: int = 256
    fov: str = ""
    beam_major_arcsec: float = 0.0
    beam_minor_arcsec: float = 0.0
    pixel_scale_arcsec: float = 0.0
    
    # --- Image Statistics ---
    mean_image_min: float = 0.0
    mean_image_max: float = 0.0
    mean_image_median: float = 0.0
    std_image_median: float = 0.0
    variability_map_median: float = 0.0
    variability_map_max: float = 0.0
    
    # --- Source Finding ---
    n_sources_found: int = 0
    n_total_noise_refs: int = 0
    
    # --- Processing Info ---
    pipeline_version: str = "1.0.0"
    processing_timestamp: str = ""
    processing_duration_seconds: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert to single-row DataFrame."""
        return pd.DataFrame([self.to_dict()])


@dataclass
class SourceResult:
    """Extended source information with timeseries data."""
    # Basic info from SourceInfo
    source_id: int = 0
    x_pixel: float = 0.0
    y_pixel: float = 0.0
    xi_pixel: int = 0
    yi_pixel: int = 0
    ra_deg: float = 0.0
    dec_deg: float = 0.0
    ra_hms: str = ""
    dec_dms: str = ""
    
    # Flux info
    peak_flux_variability: float = 0.0
    total_flux_variability: float = 0.0
    
    # Image values at source position
    mean_image_value: float = 0.0
    std_image_value: float = 0.0
    variability_value: float = 0.0
    
    # Timeseries statistics (raw)
    raw_ts_mean: float = 0.0
    raw_ts_std: float = 0.0
    raw_ts_min: float = 0.0
    raw_ts_max: float = 0.0
    
    # Timeseries statistics (filtered)
    filtered_ts_std: float = 0.0
    
    # Background reference info
    n_bg_refs: int = 0
    bg_ref_coords: str = ""  # JSON string of coordinates
    
    # Noise reference statistics (mean of all refs)
    noise_raw_mean: float = 0.0
    noise_raw_std: float = 0.0
    noise_filtered_std: float = 0.0
    
    # SNR estimates
    snr_variability: float = 0.0  # source variability / noise variability
    
    # Modulation index: IPS-band RMS (from PSD) / mean flux
    modulation_index: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return asdict(self)


# =============================================================================
# PIPELINE CLASS
# =============================================================================

class CRACOIPSPipeline:
    """
    Main CRACO IPS Pipeline Class.
    
    Orchestrates the complete workflow from UVFITS to catalogs and plots.
    """
    
    # === Hardcoded pipeline constants ===
    NPIX = 256
    FOV = "1.1deg"
    CHUNK_SIZE = 300
    DM = 0.0
    FILTER_ORDER = 2
    PLOT_DPI = 150
    
    # RFI detection
    RFI_N_SAMPLES = 6
    RFI_NT_PER_SAMPLE = 200
    RFI_BASELINE_WIDTH = 45
    RFI_IQRM_RADIUS = 15
    RFI_IQRM_THRESH = 4.5
    RFI_DILATE = 1
    RFI_EDGE_FLAG_FRAC = 0.02
    
    # Source finding
    BDSF_THRESH_PIX = 6.0
    BDSF_THRESH_ISL = 4.0
    
    # Background references
    BG_N_REFS = 4
    BG_SEP_FWHM = 4.0
    BG_PATCH_SIZE = 5
    
    # PSD
    PSD_NPERSEG_FULL = 256
    PSD_NPERSEG_SMOOTH = 64
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        
        # Auto-detect calibration file
        self.config.auto_detect_cal()
        
        self.config.validate()
        
        # Initialize result containers
        self.results = PipelineResults()
        self.source_results: List[SourceResult] = []
        
        # Data containers
        self.loader: Optional[UVFITSLoader] = None
        self.filter_params: Optional[IPSFilterParams] = None
        self.rfi_result: Optional[RFIFlagResult] = None
        self.imager: Optional[IPSImager] = None
        self.imgcube: Optional[np.ndarray] = None
        self.mean_image: Optional[np.ndarray] = None
        self.median_image: Optional[np.ndarray] = None
        self.std_image: Optional[np.ndarray] = None
        self.var_image: Optional[np.ndarray] = None
        self.sources: List[SourceInfo] = []
        self.timeseries_data: Dict[int, Dict[str, Any]] = {}
        
        # Timing
        self._start_time: Optional[datetime] = None
        
        # Setup output directory structure
        self._setup_output_dirs()
    
    def _setup_output_dirs(self) -> None:
        """Create output directory structure."""
        uvfits_name = Path(self.config.uvfits_path).stem
        self.output_base = Path(self.config.output_dir) / uvfits_name
        
        self.dirs = {
            'root': self.output_base,
            'data': self.output_base / 'data',
            'timeseries': self.output_base / 'timeseries',
            'plots': self.output_base / 'plots',
            'catalogs': self.output_base / 'catalogs',
        }
        
        for d in self.dirs.values():
            d.mkdir(parents=True, exist_ok=True)
    
    def _log(self, msg: str, header: bool = False) -> None:
        """Print log message if verbose."""
        if self.config.verbose:
            if header:
                print("\n" + "=" * 60)
                print(msg)
                print("=" * 60)
            else:
                print(msg)
    
    @staticmethod
    def _style_image_axes(ax, wcs=None) -> None:
        """Apply consistent styling to image subplot axes."""
        if wcs:
            ax.coords[0].set_axislabel("RA", fontsize=10)
            ax.coords[1].set_axislabel("Dec", fontsize=10)
            ax.coords[0].set_ticklabel(size=9)
            ax.coords[1].set_ticklabel(size=9)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)
            spine.set_color('gray')
    
    # =========================================================================
    # STEP 1: Load Data
    # =========================================================================
    
    def load_data(self) -> None:
        """Load UVFITS data and extract metadata."""
        self._log("STEP 1: Loading UVFITS Data", header=True)
        
        self.loader = UVFITSLoader(self.config.uvfits_path)
        
        # Determine time range: use full data if not specified
        if self.config.tstart is None:
            req_tstart = self.loader.sample_start
        else:
            req_tstart = self.config.tstart
        if self.config.tend is None:
            req_tend = self.loader.sample_end
        else:
            req_tend = self.config.tend
        
        tstart, tend = self.loader.normalize_time_range(req_tstart, req_tend)
        self.config.tstart = tstart
        self.config.tend = tend
        
        # Log auto-detected cal file
        if self.config.cal_file:
            self._log(f"Calibration file: {self.config.cal_file}")
        
        # Populate results
        self.results.uvfits_name = Path(self.config.uvfits_path).stem
        self.results.uvfits_path = str(self.config.uvfits_path)
        self.results.observation_start = self.loader.t_start.iso
        self.results.phase_center_ra = self.loader.ra_deg
        self.results.phase_center_dec = self.loader.dec_deg
        self.results.phase_center_str = self.loader.phase_center.to_string('hmsdms')
        
        self.results.dt_seconds = self.loader.dt
        self.results.fs_hz = self.loader.fs
        self.results.tstart = tstart
        self.results.tend = tend
        self.results.n_samples = tend - tstart + 1
        self.results.duration_seconds = self.results.n_samples * self.loader.dt
        
        self.results.fmin_mhz = self.loader.fmin / 1e6
        self.results.fmax_mhz = self.loader.fmax / 1e6
        self.results.center_freq_mhz = self.loader.center_freq_hz / 1e6
        self.results.nchan = self.loader.nchan
        
        self._log(self.loader.summary())
        self._log(f"Processing range: {tstart} – {tend} ({self.results.n_samples} samples, {self.results.duration_seconds:.1f}s)")
    
    # =========================================================================
    # STEP 2: Calculate Bandpass Filters
    # =========================================================================
    
    def calculate_filters(self) -> None:
        """Calculate IPS bandpass filter parameters based on solar elongation."""
        self._log("STEP 2: Calculating IPS Bandpass Filters", header=True)
        
        # Calculate mid-observation time
        t_mid = self.loader.t_start + (self.results.duration_seconds / 2) * u.s
        
        ips_calc = IPSFilterCalculator(
            self.loader.ra_deg,
            self.loader.dec_deg,
            t_mid,
            self.loader.dt
        )
        
        self.filter_params = ips_calc.compute(self.results.n_samples)
        
        # Apply overrides if specified
        if self.config.hp_cutoff_override is not None:
            self.filter_params.hp_hz = self.config.hp_cutoff_override
        if self.config.lp_cutoff_override is not None:
            self.filter_params.lp_hz = self.config.lp_cutoff_override
        
        # Store in results
        self.results.solar_elongation_deg = self.filter_params.elong_deg
        self.results.hp_cutoff_hz = self.filter_params.hp_hz
        self.results.lp_cutoff_hz = self.filter_params.lp_hz
        self.results.filter_order = self.FILTER_ORDER
        
        self._log(f"Solar elongation: {self.filter_params.elong_deg:.1f}°")
        self._log(f"Nyquist frequency: {self.filter_params.fnyq:.2f} Hz")
        self._log(f"Bandpass filter: {self.filter_params.hp_hz:.4f} – {self.filter_params.lp_hz:.2f} Hz")
    
    # =========================================================================
    # STEP 3: RFI Detection
    # =========================================================================
    
    def detect_rfi(self) -> None:
        """Detect and flag RFI, or load pre-computed flags."""
        self._log("STEP 3: RFI Detection", header=True)
        
        if not self.config.rfi_flag_file:
            flagger = RFIFlagger(
                self.loader.canduvfits,
                self.loader.nchan,
                self.loader.freqs_mhz
            )
            
            self.rfi_result = flagger.compute_flags(
                tstart=self.config.tstart,
                tend=self.config.tend,
                n_samples=self.RFI_N_SAMPLES,
                nt_per_sample=self.RFI_NT_PER_SAMPLE,
                baseline_width=self.RFI_BASELINE_WIDTH,
                iqrm_radius=self.RFI_IQRM_RADIUS,
                iqrm_thresh=self.RFI_IQRM_THRESH,
                dilate=self.RFI_DILATE,
                edge_flag_frac=self.RFI_EDGE_FLAG_FRAC,
                verbose=self.config.verbose
            )
            
            # Save RFI flags
            flagger.save_flags(
                self.rfi_result,
                self.dirs['data'],
                prefix="rfi_flags",
                params={
                    'baseline_width': self.RFI_BASELINE_WIDTH,
                    'iqrm_radius': self.RFI_IQRM_RADIUS,
                    'iqrm_thresh': self.RFI_IQRM_THRESH,
                    'dilate': self.RFI_DILATE,
                    'edge_flag_frac': self.RFI_EDGE_FLAG_FRAC,
                }
            )
        else:
            # Load pre-computed flags
            self._log(f"Loading RFI flags from: {self.config.rfi_flag_file}")
            flag_path = Path(self.config.rfi_flag_file)
            
            if flag_path.suffix == '.txt':
                flagchan_str = flag_path.read_text().strip()
                flagged_channels = strrange_to_chans(flagchan_str)
            elif flag_path.suffix == '.json':
                with open(flag_path) as f:
                    data = json.load(f)
                flagchan_str = data.get('flagchan_str', '')
                flagged_channels = data.get('flagged_channels', strrange_to_chans(flagchan_str))
            else:
                raise ValueError(f"Unknown flag file format: {flag_path.suffix}")
            
            # Create a minimal RFIFlagResult
            self.rfi_result = RFIFlagResult(
                flagged_channels=flagged_channels,
                flagchan_str=flagchan_str,
                n_flagged=len(flagged_channels),
                n_total=self.loader.nchan,
                edge_flags=np.zeros(self.loader.nchan, dtype=bool),
                iqrm_flags=np.zeros(self.loader.nchan, dtype=bool),
                metric=np.zeros(self.loader.nchan),
                baseline=np.zeros(self.loader.nchan),
            )
            self._log(f"Loaded {len(flagged_channels)} flagged channels")
        
        # Store in results
        self.results.n_flagged_channels = self.rfi_result.n_flagged
        self.results.flag_fraction = self.rfi_result.flag_fraction
        self.results.flagchan_str = self.rfi_result.flagchan_str
    
    # =========================================================================
    # STEP 4: Create Plan + Image Cube
    # =========================================================================
    
    def generate_imagecube(self) -> None:
        """Create imaging plan and generate image cube."""
        self._log("STEP 4: Generating Image Cube", header=True)
        
        self.imager = IPSImager(
            self.loader.canduvfits,
            npix=self.NPIX,
            fov=self.FOV
        )
        self.imager.setup_plan((self.config.tstart + self.config.tend) // 2)
        
        self._log(self.imager.summary())
        
        self.imgcube = self.imager.generate_cube(
            tstart=self.config.tstart,
            tend=self.config.tend,
            flagchan_str=self.rfi_result.flagchan_str,
            cal_file=self.config.cal_file,
            chunk_size=self.CHUNK_SIZE,
            dm=self.DM,
            verbose=self.config.verbose
        )
        
        # Store imaging info
        self.results.npix = self.NPIX
        self.results.fov = self.FOV
        self.results.beam_major_arcsec = self.imager.synth_beam_maj.arcsec
        self.results.beam_minor_arcsec = self.imager.synth_beam_min.arcsec
        self.results.pixel_scale_arcsec = self.imager.pixel_scale.arcsec
        
        # Save image cube
        cube_path = self.dirs['data'] / f"{self.results.uvfits_name}_imagecube.npy"
        np.save(cube_path, self.imgcube)
        self._log(f"Saved image cube: {cube_path}")
    
    # =========================================================================
    # STEP 5: Compute Image Statistics
    # =========================================================================
    
    def compute_image_statistics(self) -> None:
        """Compute mean, median, std of image cube."""
        self._log("STEP 5: Computing Image Statistics", header=True)
        
        self.mean_image = np.nanmean(self.imgcube, axis=0).astype(np.float32)
        self.median_image = np.nanmedian(self.imgcube, axis=0).astype(np.float32)
        self.std_image = np.nanstd(self.imgcube, axis=0).astype(np.float32)
        
        # Store statistics
        self.results.mean_image_min = float(np.nanmin(self.mean_image))
        self.results.mean_image_max = float(np.nanmax(self.mean_image))
        self.results.mean_image_median = float(np.nanmedian(self.mean_image))
        self.results.std_image_median = float(np.nanmedian(self.std_image))
        
        self._log(f"Mean image: min={self.results.mean_image_min:.2e}, max={self.results.mean_image_max:.2e}")
        self._log(f"StdDev image: median={self.results.std_image_median:.2e}")
    
    # =========================================================================
    # STEP 6: Compute Variability Map
    # =========================================================================
    
    def compute_variability_map(self) -> None:
        """Compute bandpass-filtered variability map."""
        self._log("STEP 6: Computing Variability Map", header=True)
        
        var_mapper = VariabilityMapper(
            self.filter_params.hp_hz,
            self.filter_params.lp_hz,
            self.loader.fs,
            filter_order=self.FILTER_ORDER
        )
        
        self.var_image = var_mapper.compute(self.imgcube)
        
        self.results.variability_map_median = float(np.median(self.var_image))
        self.results.variability_map_max = float(np.max(self.var_image))
        
        self._log(f"Variability map: median={self.results.variability_map_median:.2e}, max={self.results.variability_map_max:.2e}")
        
        # Save variability map
        var_path = self.dirs['data'] / f"{self.results.uvfits_name}_variability.npy"
        np.save(var_path, self.var_image)
        self._log(f"Saved variability map: {var_path}")
    
    # =========================================================================
    # STEP 7: Source Finding + Noise Reference Finding
    # =========================================================================
    
    def find_sources(self) -> None:
        """Find sources and select noise reference pixels."""
        self._log("STEP 7: Source Finding", header=True)
        
        finder = SourceFinder(
            self.var_image,
            self.imager.wcs,
            self.imager.synth_beam_maj,
            self.imager.synth_beam_min,
            self.loader.center_freq_hz
        )
        
        self.sources = finder.find_sources(
            thresh_pix=self.BDSF_THRESH_PIX,
            thresh_isl=self.BDSF_THRESH_ISL,
            rms_box=None,  # Auto-calculated from image dimensions
            verbose=self.config.verbose
        )
        
        self.results.n_sources_found = len(self.sources)
        
        if self.sources:
            self.sources = finder.add_background_refs(
                self.sources,
                self.imager.beam_maj_pix,
                n_refs=self.BG_N_REFS,
                sep_fwhm=self.BG_SEP_FWHM,
                patch_size=self.BG_PATCH_SIZE,
                verbose=self.config.verbose
            )
            
            self.results.n_total_noise_refs = sum(len(s.bg_refs) for s in self.sources)
    
    # =========================================================================
    # STEP 8: Extract Timeseries
    # =========================================================================
    
    def extract_timeseries(self) -> None:
        """Extract and process timeseries for all sources."""
        self._log("STEP 8: Extracting Timeseries", header=True)
        
        if not self.sources:
            self._log("No sources to analyze")
            return
        
        analyzer = TimeseriesAnalyzer(
            self.imgcube,
            self.loader.dt,
            self.filter_params.hp_hz,
            self.filter_params.lp_hz,
            filter_order=self.FILTER_ORDER
        )
        
        time_array = analyzer.time_s
        
        for src in self.sources:
            self._log(f"  Processing source {src.id}...")
            
            # Extract raw timeseries
            raw_ts = analyzer.extract_timeseries(src.xi, src.yi)
            filtered_ts = analyzer.bandpass_filter(raw_ts)
            
            # Extract noise reference timeseries
            noise_raw = [analyzer.extract_timeseries(rx, ry) for rx, ry in src.bg_refs]
            noise_filtered = [analyzer.bandpass_filter(ts) for ts in noise_raw]
            
            # Compute PSDs
            f_full, psd_full = analyzer.compute_psd(raw_ts, nperseg=self.PSD_NPERSEG_FULL)
            f_smooth, psd_smooth = analyzer.compute_psd(raw_ts, nperseg=self.PSD_NPERSEG_SMOOTH)
            
            noise_psds_full = [analyzer.compute_psd(ts, nperseg=self.PSD_NPERSEG_FULL) for ts in noise_raw]
            noise_psds_smooth = [analyzer.compute_psd(ts, nperseg=self.PSD_NPERSEG_SMOOTH) for ts in noise_raw]
            
            # Store all data
            self.timeseries_data[src.id] = {
                'time_s': time_array,
                'raw': raw_ts,
                'filtered': filtered_ts,
                'psd_freq_full': f_full,
                'psd_power_full': psd_full,
                'psd_freq_smooth': f_smooth,
                'psd_power_smooth': psd_smooth,
                'noise_raw': noise_raw,
                'noise_filtered': noise_filtered,
                'noise_psds_full': noise_psds_full,
                'noise_psds_smooth': noise_psds_smooth,
                'bg_refs': src.bg_refs,
            }
            
            # Create SourceResult with statistics
            noise_raw_stds = [np.std(ts) for ts in noise_raw]
            noise_filtered_stds = [np.std(ts) for ts in noise_filtered]
            
            src_result = SourceResult(
                source_id=src.id,
                x_pixel=src.x,
                y_pixel=src.y,
                xi_pixel=src.xi,
                yi_pixel=src.yi,
                ra_deg=src.ra,
                dec_deg=src.dec,
                ra_hms=src.ra_hms,
                dec_dms=src.dec_dms,
                peak_flux_variability=src.peak_flux,
                total_flux_variability=src.total_flux,
                mean_image_value=float(self.mean_image[src.yi, src.xi]),
                std_image_value=float(self.std_image[src.yi, src.xi]),
                variability_value=float(self.var_image[src.yi, src.xi]),
                raw_ts_mean=float(np.mean(raw_ts)),
                raw_ts_std=float(np.std(raw_ts)),
                raw_ts_min=float(np.min(raw_ts)),
                raw_ts_max=float(np.max(raw_ts)),
                filtered_ts_std=float(np.std(filtered_ts)),
                n_bg_refs=len(src.bg_refs),
                bg_ref_coords=json.dumps(src.bg_refs),
                noise_raw_mean=float(np.mean([np.mean(ts) for ts in noise_raw])) if noise_raw else 0.0,
                noise_raw_std=float(np.mean(noise_raw_stds)) if noise_raw_stds else 0.0,
                noise_filtered_std=float(np.mean(noise_filtered_stds)) if noise_filtered_stds else 0.0,
                snr_variability=float(np.std(filtered_ts) / np.mean(noise_filtered_stds)) if noise_filtered_stds and np.mean(noise_filtered_stds) > 0 else 0.0,
            )
            
            # Compute modulation index: IPS-band RMS (from PSD integration) / mean flux
            ips_rms = analyzer.compute_ips_rms_from_psd(raw_ts, nperseg=self.PSD_NPERSEG_FULL)
            mean_flux = float(np.mean(raw_ts))
            if abs(mean_flux) > 0:
                src_result.modulation_index = float(ips_rms / abs(mean_flux))
            else:
                src_result.modulation_index = 0.0
            
            self.source_results.append(src_result)
        
        # Save timeseries
        self._save_timeseries()
    
    def _save_timeseries(self) -> None:
        """Save all timeseries data to files."""
        for src_id, data in self.timeseries_data.items():
            ts_path = self.dirs['timeseries'] / f"source_{src_id}_timeseries.npz"
            
            # Prepare noise arrays
            noise_raw_arr = np.array(data['noise_raw']) if data['noise_raw'] else np.array([])
            noise_filtered_arr = np.array(data['noise_filtered']) if data['noise_filtered'] else np.array([])
            
            np.savez(
                ts_path,
                time_s=data['time_s'],
                raw=data['raw'],
                filtered=data['filtered'],
                psd_freq_full=data['psd_freq_full'],
                psd_power_full=data['psd_power_full'],
                psd_freq_smooth=data['psd_freq_smooth'],
                psd_power_smooth=data['psd_power_smooth'],
                noise_raw=noise_raw_arr,
                noise_filtered=noise_filtered_arr,
                bg_refs=np.array(data['bg_refs']),
            )
        
        self._log(f"Saved {len(self.timeseries_data)} timeseries files to {self.dirs['timeseries']}")
    
    # =========================================================================
    # STEP 9: Generate Plots
    # =========================================================================
    
    def generate_plots(self) -> None:
        """Generate all diagnostic plots."""
        self._generate_overview_plot()
        
        if self.sources:
            self._generate_source_plots()
    
    def _generate_overview_plot(self) -> None:
        """Generate Plot Group 1: Overview plots."""
        self._log("STEP 9a: Generating Overview Plots", header=True)
        
        wcs = self.imager.wcs if self.imager else None
        subplot_kw = {'projection': wcs} if wcs else {}
        
        fig = plt.figure(figsize=(22, 11))
        
        # 2 rows x 4 cols grid
        gs_main = GridSpec(2, 4, figure=fig, width_ratios=[1, 1, 1, 1], height_ratios=[1, 1],
                           wspace=0.25, hspace=0.22)
        gs_main.update(left=0.04, right=0.96, top=0.90, bottom=0.05)
        
        # --- Top Row ---
        
        # RFI Flagging Summary (spans columns 0-1)
        ax_rfi = fig.add_subplot(gs_main[0, 0:2])
        if self.rfi_result.metric.any():
            order = np.argsort(self.loader.freqs_mhz)
            f_sorted = self.loader.freqs_mhz[order]
            m_sorted = self.rfi_result.metric[order]
            b_sorted = self.rfi_result.baseline[order]
            flags_sorted = (self.rfi_result.edge_flags | self.rfi_result.iqrm_flags)[order]
            
            ax_rfi.plot(f_sorted, m_sorted, lw=0.8, color='steelblue', label="Per-channel σ")
            ax_rfi.plot(f_sorted, b_sorted, lw=1.5, color='darkorange', label="Baseline")
            
            # Shade flagged regions
            if flags_sorted.any():
                idx = np.where(flags_sorted)[0]
                if len(idx) > 0:
                    breaks = np.where(np.diff(idx) > 1)[0]
                    seg_starts = np.r_[idx[0], idx[breaks + 1]]
                    seg_ends = np.r_[idx[breaks], idx[-1]]
                    for s, e in zip(seg_starts, seg_ends):
                        ax_rfi.axvspan(f_sorted[s], f_sorted[e], alpha=0.3, color='red', lw=0)
            
            ax_rfi.set_xlabel("Frequency (MHz)", fontsize=11)
            ax_rfi.set_ylabel("σ(|vis|)", fontsize=11)
            ax_rfi.legend(loc='best', frameon=True, fontsize=10, framealpha=0.9)
            ax_rfi.grid(True, alpha=0.3)
        ax_rfi.set_title(
            f"RFI Flagging: {self.results.n_flagged_channels}/{self.results.nchan} channels "
            f"({self.results.flag_fraction*100:.1f}%)", fontsize=12, fontweight='bold'
        )
        ax_rfi.tick_params(labelsize=10)
        self._style_image_axes(ax_rfi)
        
        # Variability Map (column 2)
        ax_var = fig.add_subplot(gs_main[0, 2], **subplot_kw)
        im_var = ax_var.imshow(self.var_image, origin='lower', cmap='viridis')
        cbar = plt.colorbar(im_var, ax=ax_var, fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=9)
        ax_var.set_title(f"Variability ({self.results.hp_cutoff_hz:.3f}–{self.results.lp_cutoff_hz:.2f} Hz)",
                        fontsize=12, fontweight='bold')
        self._style_image_axes(ax_var, wcs)
        
        # StdDev - Variability (column 3)
        ax_diff_top = fig.add_subplot(gs_main[0, 3], **subplot_kw)
        diff_map = self.std_image - self.var_image
        im_diff = ax_diff_top.imshow(diff_map, origin='lower', cmap='viridis')
        cbar = plt.colorbar(im_diff, ax=ax_diff_top, fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=9)
        ax_diff_top.set_title("StdDev − Variability", fontsize=12, fontweight='bold')
        self._style_image_axes(ax_diff_top, wcs)
        
        # --- Bottom Row ---
        
        # Variability + Sources/Noise Detections (column 0)
        ax_var_src = fig.add_subplot(gs_main[1, 0], **subplot_kw)
        im_var_src = ax_var_src.imshow(self.var_image, origin='lower', cmap='inferno')
        cbar = plt.colorbar(im_var_src, ax=ax_var_src, fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=9)
        
        # Define distinct colors for each source
        source_colors = plt.cm.tab10(np.linspace(0, 1, max(len(self.sources), 1)))
        
        # Mark sources
        for i, src in enumerate(self.sources):
            src_color = source_colors[i % len(source_colors)]
            circ = Circle((src.x, src.y), radius=self.imager.beam_maj_pix * 1.5 if self.imager else 8,
                           fill=False, edgecolor=src_color, linewidth=2,
                           transform=ax_var_src.get_transform('pixel'))
            ax_var_src.add_patch(circ)
            ax_var_src.text(src.x + 3, src.y + 3, f"{src.id}", color=src_color, fontsize=10,
                            fontweight='bold', transform=ax_var_src.get_transform('pixel'))
            
            # Noise refs (same color, lower alpha)
            for rx, ry in src.bg_refs:
                ax_var_src.scatter(
                    rx, ry, marker='x', s=60, c=[src_color], alpha=0.6,
                    linewidths=1.5, transform=ax_var_src.get_transform('pixel')
                )
        
        ax_var_src.set_title(f"Variability + Sources ({len(self.sources)})",
                            fontsize=12, fontweight='bold')
        self._style_image_axes(ax_var_src, wcs)
        
        # Mean Image (column 1)
        ax_mean = fig.add_subplot(gs_main[1, 1], **subplot_kw)
        im_mean = ax_mean.imshow(self.mean_image, origin='lower', cmap='viridis')
        cbar = plt.colorbar(im_mean, ax=ax_mean, fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=9)
        ax_mean.set_title("Mean", fontsize=12, fontweight='bold')
        self._style_image_axes(ax_mean, wcs)
        
        # Median Image (column 2)
        ax_med = fig.add_subplot(gs_main[1, 2], **subplot_kw)
        im_med = ax_med.imshow(self.median_image, origin='lower', cmap='viridis')
        cbar = plt.colorbar(im_med, ax=ax_med, fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=9)
        ax_med.set_title("Median", fontsize=12, fontweight='bold')
        self._style_image_axes(ax_med, wcs)
        
        # log(StdDev) Image (column 3)
        ax_logstd = fig.add_subplot(gs_main[1, 3], **subplot_kw)
        log_std = np.log10(np.clip(self.std_image, 1e-10, None))
        im_logstd = ax_logstd.imshow(log_std, origin='lower', cmap='viridis')
        cbar = plt.colorbar(im_logstd, ax=ax_logstd, fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=9)
        ax_logstd.set_title("log₁₀(StdDev)", fontsize=12, fontweight='bold')
        self._style_image_axes(ax_logstd, wcs)
        
        # Overall title
        fig.suptitle(
            f"IPS Pipeline Overview: {self.results.uvfits_name}   │   "
            f"Elongation: {self.results.solar_elongation_deg:.1f}°   │   "
            f"Samples: {self.results.n_samples} ({self.results.duration_seconds:.1f}s)   │   "
            f"Sources: {self.results.n_sources_found}",
            fontsize=16, fontweight='bold', y=0.96
        )
        
        # Save
        plot_path = self.dirs['plots'] / f"{self.results.uvfits_name}_overview.png"
        fig.savefig(plot_path, dpi=self.PLOT_DPI, bbox_inches='tight', 
                    facecolor='white', edgecolor='none')
        plt.close(fig)
        self._log(f"Saved overview plot: {plot_path}")
    
    def _generate_source_plots(self) -> None:
        """Generate Plot Group 2: Individual source plots."""
        self._log("STEP 9b: Generating Source Plots", header=True)
        
        wcs = self.imager.wcs if self.imager else None
        
        for src in self.sources:
            if src.id not in self.timeseries_data:
                continue
            
            data = self.timeseries_data[src.id]
            
            # Layout:
            fig = plt.figure(figsize=(22, 12))
            gs_main = GridSpec(2, 2, figure=fig, width_ratios=[10, 25], height_ratios=[14, 8],
                               wspace=0.18, hspace=0.25)
            gs_main.update(left=0.04, right=0.96, top=0.92, bottom=0.05)
            
            ref_colors = plt.cm.Set2(np.linspace(0, 1, max(len(src.bg_refs), 1)))
            
            # Mean Image (top-left)
            subplot_kw = {'projection': wcs} if wcs else {}
            ax_img = fig.add_subplot(gs_main[0, 0], **subplot_kw)
            im = ax_img.imshow(self.mean_image, origin='lower', cmap='viridis')
            
            # Draw circle around source
            circle = Circle((src.x, src.y), radius=self.imager.beam_maj_pix * 1.5 if self.imager else 8,
                             fill=False, edgecolor='red', linewidth=2.5,
                             transform=ax_img.get_transform('pixel'))
            ax_img.add_patch(circle)
            ax_img.text(src.x + 5, src.y + 5, f"S{src.id}", color='red',
                        fontsize=11, fontweight='bold',
                        transform=ax_img.get_transform('pixel'))
            
            # Mark noise refs with distinct colors
            for i, (rx, ry) in enumerate(src.bg_refs):
                ax_img.scatter(rx, ry, marker='x', s=100, c=[ref_colors[i]], linewidths=2,
                               transform=ax_img.get_transform('pixel'))
            
            ax_img.set_title(f"Mean Image – Source {src.id}\n({src.ra_hms}, {src.dec_dms})",
                            fontsize=11, fontweight='bold')
            cbar = plt.colorbar(im, ax=ax_img, fraction=0.046, pad=0.02)
            cbar.ax.tick_params(labelsize=9)
            if wcs:
                ax_img.coords[0].set_axislabel("RA", fontsize=10)
                ax_img.coords[1].set_axislabel("Dec", fontsize=10)
                ax_img.coords[0].set_ticklabel(size=9)
                ax_img.coords[1].set_ticklabel(size=9)
            
            # Stacked Timeseries (top-right)
            gs_ts = gs_main[0, 1].subgridspec(2, 1, hspace=0.30)
            
            # Raw Timeseries
            ax_raw = fig.add_subplot(gs_ts[0])
            ax_raw.plot(data['time_s'], data['raw'], 'b-', lw=0.9, label=f"Source {src.id}")
            
            for i, (ts, (rx, ry)) in enumerate(zip(data['noise_raw'], data['bg_refs'])):
                ax_raw.plot(data['time_s'], ts, '-', lw=0.6, alpha=0.6,
                            color=ref_colors[i], label=f"Ref ({rx},{ry})")
            
            ax_raw.set_xlabel("Time (s)", fontsize=10)
            ax_raw.set_ylabel("Flux", fontsize=10)
            ax_raw.set_title("Raw Timeseries", fontsize=11, fontweight='bold')
            ax_raw.legend(loc='best', fontsize=8, ncol=min(len(data['noise_raw']) + 1, 5),
                          framealpha=0.9)
            ax_raw.grid(True, alpha=0.3)
            ax_raw.set_xlim([data['time_s'][0], data['time_s'][-1]])
            ax_raw.tick_params(labelsize=9)
            
            # Filtered Timeseries
            ax_filt = fig.add_subplot(gs_ts[1])
            ax_filt.plot(data['time_s'], data['filtered'], 'b-', lw=0.9, label=f"Source {src.id}")
            
            for i, (ts, (rx, ry)) in enumerate(zip(data['noise_filtered'], data['bg_refs'])):
                ax_filt.plot(data['time_s'], ts, '-', lw=0.6, alpha=0.6,
                             color=ref_colors[i], label=f"Ref ({rx},{ry})")
            
            ax_filt.axhline(0, color='gray', ls='--', lw=0.8, alpha=0.5)
            ax_filt.set_xlabel("Time (s)", fontsize=10)
            ax_filt.set_ylabel("Flux (filtered)", fontsize=10)
            ax_filt.set_title(
                f"Bandpassed Timeseries ({self.results.hp_cutoff_hz:.3f}–{self.results.lp_cutoff_hz:.2f} Hz)",
                fontsize=11, fontweight='bold'
            )
            ax_filt.legend(loc='best', fontsize=8, ncol=min(len(data['noise_filtered']) + 1, 5),
                           framealpha=0.9)
            ax_filt.grid(True, alpha=0.3)
            ax_filt.set_xlim([data['time_s'][0], data['time_s'][-1]])
            ax_filt.tick_params(labelsize=9)
            
            # Statistics Panel (bottom-left)
            ax_text = fig.add_subplot(gs_main[1, 0])
            ax_text.axis('off')
            ax_text.set_xlim(0, 1)
            ax_text.set_ylim(0, 1)
            
            src_result = next((sr for sr in self.source_results if sr.source_id == src.id), None)
            if src_result:
                box = FancyBboxPatch((0.05, 0.02), 0.90, 0.96,
                                     boxstyle="round,pad=0.02,rounding_size=0.02",
                                     facecolor='#FFFEF5', edgecolor='#666666',
                                     linewidth=1.5, transform=ax_text.transAxes,
                                     zorder=0, clip_on=False)
                ax_text.add_patch(box)
                
                # Title centered at top (inside the box)
                ax_text.text(0.5, 0.93, f"Source {src.id} Statistics",
                             transform=ax_text.transAxes, fontsize=13, fontweight='bold',
                             ha='center', va='top', zorder=1, clip_on=True)
                
                # Create structured table with clean formatting
                # Define rows: (label, value, is_separator) tuples
                stats_rows = [
                    ("Position", f"{src_result.ra_hms}", False),
                    ("", f"{src_result.dec_dms}", False),
                    ("Pixel", f"({src_result.xi_pixel}, {src_result.yi_pixel})", False),
                    ("", "", True),  # separator
                    ("Variability", f"{src_result.variability_value:.3e}", False),
                    ("Mean Flux", f"{src_result.mean_image_value:.3e}", False),
                    ("StdDev Flux", f"{src_result.std_image_value:.3e}", False),
                    ("", "", True),  # separator
                    ("Raw TS σ", f"{src_result.raw_ts_std:.3e}", False),
                    ("Filtered TS σ", f"{src_result.filtered_ts_std:.3e}", False),
                    ("", "", True),  # separator
                    ("Noise Refs", f"{src_result.n_bg_refs}", False),
                    ("Noise Filt σ", f"{src_result.noise_filtered_std:.3e}", False),
                    ("", "", True),  # separator
                    ("SNR (var)", f"{src_result.snr_variability:.2f}", False),
                    ("Mod. Index", f"{src_result.modulation_index:.4f}", False),
                ]
                
                # Dynamically calculate y-step to fit all rows inside the box
                y_top = 0.86     # first row y-position (below title)
                y_bottom = 0.06  # last row y-position (above box bottom)
                n_rows = len(stats_rows)
                y_step = (y_top - y_bottom) / max(n_rows - 1, 1)
                
                for i, (label, value, is_sep) in enumerate(stats_rows):
                    y_pos = y_top - i * y_step
                    if is_sep:
                        # Draw separator line using plot
                        ax_text.plot([0.12, 0.88], [y_pos + y_step * 0.4, y_pos + y_step * 0.4],
                                    color='#CCCCCC', linewidth=1,
                                    transform=ax_text.transAxes, zorder=1, clip_on=True)
                    else:
                        # Draw label (bold) and value
                        ax_text.text(0.12, y_pos, label, transform=ax_text.transAxes,
                                    fontsize=10, fontweight='bold', ha='left', va='center',
                                    fontfamily='sans-serif', zorder=1, clip_on=True)
                        ax_text.text(0.88, y_pos, value, transform=ax_text.transAxes,
                                    fontsize=10, ha='right', va='center',
                                    fontfamily='monospace', zorder=1, clip_on=True)
            
            # Power Spectra (bottom-right)
            gs_psd = gs_main[1, 1].subgridspec(1, 2, wspace=0.20)
            
            # Compute shared x-axis range from full PSD (which has wider range)
            f_full = data['psd_freq_full']
            shared_xlim = [f_full[1], f_full[-1]]
            
            # PSD Full
            ax_psd_full = fig.add_subplot(gs_psd[0])
            ax_psd_full.loglog(f_full[1:], data['psd_power_full'][1:], 'b-', lw=1.3,
                               label=f"Source {src.id}")
            
            for i, ((fn, psd), (rx, ry)) in enumerate(zip(data['noise_psds_full'], data['bg_refs'])):
                ax_psd_full.loglog(fn[1:], psd[1:], '-', lw=0.9, alpha=0.7,
                                   color=ref_colors[i], label=f"Ref ({rx},{ry})")
            
            ax_psd_full.axvspan(self.results.hp_cutoff_hz, self.results.lp_cutoff_hz,
                                alpha=0.2, color='green', label="IPS band")
            ax_psd_full.set_xlabel("Frequency (Hz)", fontsize=10)
            ax_psd_full.set_ylabel("PSD", fontsize=10)
            ax_psd_full.set_title(f"Power Spectrum (nperseg={self.PSD_NPERSEG_FULL})",
                                  fontsize=11, fontweight='bold')
            ax_psd_full.legend(loc='best', fontsize=8, ncol=2, framealpha=0.9)
            ax_psd_full.grid(True, alpha=0.3, which='both')
            ax_psd_full.set_xlim(shared_xlim)
            ax_psd_full.tick_params(labelsize=9)
            
            # PSD Smoothed (using same x-axis range as full)
            ax_psd_smooth = fig.add_subplot(gs_psd[1])
            f_smooth = data['psd_freq_smooth']
            ax_psd_smooth.loglog(f_smooth[1:], data['psd_power_smooth'][1:], 'b-', lw=1.3,
                                 label=f"Source {src.id}")
            
            for i, ((fn, psd), (rx, ry)) in enumerate(zip(data['noise_psds_smooth'], data['bg_refs'])):
                ax_psd_smooth.loglog(fn[1:], psd[1:], '-', lw=0.9, alpha=0.7,
                                     color=ref_colors[i], label=f"Ref ({rx},{ry})")
            
            ax_psd_smooth.axvspan(self.results.hp_cutoff_hz, self.results.lp_cutoff_hz,
                                  alpha=0.2, color='green', label="IPS band")
            ax_psd_smooth.set_xlabel("Frequency (Hz)", fontsize=10)
            ax_psd_smooth.set_ylabel("PSD", fontsize=10)
            ax_psd_smooth.set_title(f"Power Spectrum Smoothed (nperseg={self.PSD_NPERSEG_SMOOTH})",
                                    fontsize=11, fontweight='bold')
            ax_psd_smooth.legend(loc='best', fontsize=8, ncol=2, framealpha=0.9)
            ax_psd_smooth.grid(True, alpha=0.3, which='both')
            ax_psd_smooth.set_xlim(shared_xlim)
            ax_psd_smooth.tick_params(labelsize=9)
            
            # Title and save
            fig.suptitle(
                f"Source {src.id}: {src.ra_hms}, {src.dec_dms}",
                fontsize=15, fontweight='bold', y=0.97
            )
            
            # Save
            plot_path = self.dirs['plots'] / f"{self.results.uvfits_name}_source_{src.id}.png"
            fig.savefig(plot_path, dpi=self.PLOT_DPI, bbox_inches='tight', 
                        facecolor='white', edgecolor='none')
            plt.close(fig)
            self._log(f"  Saved: {plot_path.name}")
    
    # =========================================================================
    # STEP 10: Save Catalogs
    # =========================================================================
    
    def save_catalogs(self) -> None:
        """Save observation and source catalogs."""
        self._log("STEP 10: Saving Catalogs", header=True)
        
        # Finalize results
        self.results.processing_timestamp = datetime.now().isoformat()
        if self._start_time:
            self.results.processing_duration_seconds = (datetime.now() - self._start_time).total_seconds()
        
        # Save observation metadata CSV
        obs_df = self.results.to_dataframe()
        obs_path = self.dirs['catalogs'] / f"{self.results.uvfits_name}_observation.csv"
        obs_df.to_csv(obs_path, index=False)
        self._log(f"Saved observation catalog: {obs_path}")
        
        # Save observation metadata JSON (more complete)
        obs_json_path = self.dirs['catalogs'] / f"{self.results.uvfits_name}_observation.json"
        with open(obs_json_path, 'w') as f:
            json.dump(self.results.to_dict(), f, indent=2)
        self._log(f"Saved observation JSON: {obs_json_path}")
        
        # Save source catalog
        if self.source_results:
            src_df = pd.DataFrame([sr.to_dict() for sr in self.source_results])
            src_path = self.dirs['catalogs'] / f"{self.results.uvfits_name}_sources.csv"
            src_df.to_csv(src_path, index=False)
            self._log(f"Saved source catalog: {src_path} ({len(self.source_results)} sources)")
        else:
            self._log("No sources to save")
        
        # Save configuration used
        config_path = self.dirs['catalogs'] / f"{self.results.uvfits_name}_config.json"
        with open(config_path, 'w') as f:
            json.dump(self.config.to_dict(), f, indent=2)
        self._log(f"Saved configuration: {config_path}")
    
    # =========================================================================
    # MAIN RUN METHOD
    # =========================================================================
    
    def run(self) -> PipelineResults:
        """
        Run the complete pipeline.
        
        Returns:
            PipelineResults with all observation metadata
        """
        self._start_time = datetime.now()
        
        self._log(f"CRACO IPS Pipeline v{self.results.pipeline_version}", header=True)
        self._log(f"Started: {self._start_time.isoformat()}")
        self._log(f"Output: {self.output_base}")
        
        try:
            # Step 1: Load data
            self.load_data()
            
            # Step 2: Calculate filters
            self.calculate_filters()
            
            # Step 3: RFI detection
            self.detect_rfi()
            
            # Step 4: Generate image cube
            self.generate_imagecube()
            
            # Step 5: Compute image statistics
            self.compute_image_statistics()
            
            # Step 6: Compute variability map
            self.compute_variability_map()
            
            # Step 7: Find sources
            self.find_sources()
            
            # Step 8: Extract timeseries
            self.extract_timeseries()
            
            # Step 9: Generate plots
            self.generate_plots()
            
            # Step 10: Save catalogs
            self.save_catalogs()
            
            # Summary
            duration = (datetime.now() - self._start_time).total_seconds()
            self._log("PIPELINE COMPLETE", header=True)
            self._log(f"Duration: {duration:.1f} seconds")
            self._log(f"Output directory: {self.output_base}")
            self._log(f"Sources found: {self.results.n_sources_found}")
            self._log(f"Channels flagged: {self.results.n_flagged_channels}/{self.results.nchan} ({self.results.flag_fraction*100:.1f}%)")
            
            return self.results
            
        except Exception as e:
            self._log(f"PIPELINE FAILED: {e}", header=True)
            raise


# =============================================================================
# COMMAND LINE INTERFACE
# =============================================================================

def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="CRACO IPS Pipeline - Automated interplanetary scintillation detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage (auto-detects calibration file, uses full data range)
  python run_craco_ips.py --uvfits SB080311/b10.uvfits
  
  # With explicit calibration file
  python run_craco_ips.py --uvfits data.uvfits --cal cal.npy
  
  # Override IPS filter band
  python run_craco_ips.py --uvfits data.uvfits --hp 0.2 --lp 3.0
  
  # Use pre-computed RFI flags
  python run_craco_ips.py --uvfits data.uvfits --rfi-flags flags.txt
  
  # Process specific time range
  python run_craco_ips.py --uvfits data.uvfits --tstart 0 --tend 1000
  
  # Use YAML config file
  python run_craco_ips.py config.yaml
        """
    )
    
    # Positional argument for config file
    parser.add_argument('config_file', nargs='?', help='YAML configuration file')
    
    # Input files
    input_group = parser.add_argument_group('Input Files')
    input_group.add_argument('--uvfits', '-u', dest='uvfits_path', help='Path to UVFITS file')
    input_group.add_argument('--cal', '-c', dest='cal_file', default=None,
                              help='Calibration file (.npy). Auto-detected if not specified.')
    input_group.add_argument('--rfi-flags', dest='rfi_flag_file', default=None,
                              help='Pre-computed RFI flag file (skips RFI detection)')
    
    # Output
    parser.add_argument('--output', '-o', dest='output_dir', default='ips_output',
                        help='Output directory (default: ips_output)')
    
    # Optional time range override
    range_group = parser.add_argument_group('Time Range (optional, defaults to full data range)')
    range_group.add_argument('--tstart', type=int, default=None, help='Start sample')
    range_group.add_argument('--tend', type=int, default=None, help='End sample')
    
    # Filter overrides
    filter_group = parser.add_argument_group('IPS Filter Overrides (optional, auto-calculated from solar elongation)')
    filter_group.add_argument('--hp', type=float, dest='hp_cutoff_override', default=None,
                              help='Override high-pass cutoff (Hz)')
    filter_group.add_argument('--lp', type=float, dest='lp_cutoff_override', default=None,
                              help='Override low-pass cutoff (Hz)')
    
    # Misc
    parser.add_argument('--quiet', '-q', action='store_false', dest='verbose',
                        help='Suppress progress output')
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    # Load config from file or command line
    if args.config_file and args.config_file.endswith(('.yaml', '.yml')):
        config = PipelineConfig.from_yaml(args.config_file)
        # Override with command line args
        for key, value in vars(args).items():
            if value is not None and key != 'config_file' and hasattr(config, key):
                setattr(config, key, value)
    else:
        # Build config from command line
        config_dict = {k: v for k, v in vars(args).items() 
                       if v is not None and k != 'config_file'}
        
        config = PipelineConfig(**config_dict)
    
    # Run pipeline
    pipeline = CRACOIPSPipeline(config)
    results = pipeline.run()
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
