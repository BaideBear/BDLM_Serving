"""Formal GSM8K entry points for SDAR native SGLang and SDAR Mixed-Q.

The package is intentionally self-contained under ``release/sdar_gsm``.  It
imports the registered SDAR native engine, the registered Mixed-Q driver, and
the repository's existing source/timing validators, but it never edits or
weakens the historical 90-task protocol.
"""

__all__ = ["__version__"]
__version__ = "sdar-gsm-1"
