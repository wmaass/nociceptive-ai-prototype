"""
Entry point for running the nociceptive app as a module.

Usage:
    python -m nociceptive_prototype.nociceptive_app [command] [options]
"""

import sys
import os

# Add parent to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from nociceptive_prototype.nociceptive_app.cli import main

if __name__ == '__main__':
    main()

