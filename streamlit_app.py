"""
Convenience entry point for Streamlit execution:
Run via: streamlit run streamlit_app.py
"""

import os
import sys
import runpy

ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

runpy.run_path(os.path.join(ROOT_DIR, "app", "app.py"), run_name="__main__")
