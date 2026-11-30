"""
AgriGenius launcher.
====================
TensorFlow's native DLL fails to initialize if pandas/streamlit are imported
first on Windows (pandas._libs loads a conflicting C runtime). Import TF
before touching streamlit, then hand off to the Streamlit CLI.

Usage:
    python launch_app.py [extra streamlit run args]
"""

import sys

import tensorflow  # noqa: F401  MUST precede pandas/streamlit imports

from streamlit.web import cli


def main():
    argv = ["streamlit", "run", "app.py"]
    extra = sys.argv[1:]
    argv += extra if extra else ["--server.port", "8501",
                                 "--server.headless", "true"]
    sys.argv = argv
    cli.main()


if __name__ == "__main__":
    main()
