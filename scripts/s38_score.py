#!/usr/bin/env python3
"""Official CPU-only TrackEval & CLEAR scorer for S38 (DanceTrack + SportsMOT)."""

import sys
from s37_score import main as _s37_score_main

if __name__ == "__main__":
    sys.exit(_s37_score_main())
