# req_code package - extracted CRACO/craft modules for IPS pipeline
#
# This package contains modules originally from the 'craco' and 'craft'
# packages, reorganized to work as a self-contained local package.
#
# Key modules:
#   craco_cand    - Candidate UVFITS handler (data I/O, snippets, imaging)
#   craco_plan    - Pipeline planning (image params, WCS, beam)
#   craco         - Core utilities (baseline math, coordinate transforms)
#   uvfits        - UVFITS reader
#   uvfits_meta   - UVFITS metadata wrapper
#   preprocess    - Data preprocessing
#   calibration   - Calibration routines
#   craco_kernels - Gridder/Imager kernels
#   cmdline       - Command-line utilities (strrange)
#   sigproc       - Sigproc format utilities
#   fdmt/fdmt_plan- FDMT dedispersion
#   craco_wcs     - WCS utilities
#   freq_config   - Frequency configuration
#   calc11        - Calc11 delay model
#   craftcor      - Correlator and gain solutions (MiriadGainSolutions)
#   corruvfits    - Correlation UVFITS writer
#   metadatafile  - ASKAP metadata parser
#   plotbp        - Bandpass plotting
#   boxcar        - Boxcar filter
#   vis_metadata  - Visibility metadata container
#   vcraft        - VCRAFT file abstraction
#   unpack_vcraft - VCRAFT unpacking utilities
#   crafthdr      - DADA header utilities
