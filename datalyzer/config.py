"""
The shared terminal console, safe on terminals that are not UTF-8.
"""

import codecs
import sys

from rich.console import Console

console = Console()

# Plain replacements for characters some terminals (cp1252, ascii) cannot print.
_PLAIN = {
	"\u2501": "#", "\u2192": "->", "\u2026": "...", "\u2014": "-", "\u2013": "-", "\u2212": "-",
	"\u2022": "*", "\u00d7": "x", "\u2265": ">=", "\u2264": "<=", "\u221e": "inf",
	"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'",
}


def _plain_errors(error):
	if not isinstance(error, UnicodeEncodeError):
		raise error
	bad = error.object[error.start:error.end]
	return "".join(_PLAIN.get(ch, "?") for ch in bad), error.end


codecs.register_error("datalyzer_plain", _plain_errors)


def make_output_safe() -> None:
	"""Never crash on a character the terminal cannot show: print a plain one instead."""
	for stream in (sys.stdout, sys.stderr):
		encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
		if encoding.startswith("utf") or not hasattr(stream, "reconfigure"):
			continue
		try:
			stream.reconfigure(errors="datalyzer_plain")
		except (ValueError, OSError):
			pass  # stream already closed or detached
