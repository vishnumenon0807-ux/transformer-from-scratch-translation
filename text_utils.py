"""Text cleanup shared by prepare_data.py, translate.py and evaluate.py.

Anything the model sees at test time must go through the same normalisation
it saw in training, so this lives in one place.
"""

import re
import unicodedata

WHITESPACE = re.compile(r"\s+")


def normalise(s):
    """NFC so the same Devanagari letter always has the same code points,
    then collapse whitespace. Nothing else: no lowercasing, no punctuation changes."""
    if s is None:
        return ""
    s = unicodedata.normalize("NFC", s)
    s = s.replace("​", "")  # zero-width space shows up in scraped text
    return WHITESPACE.sub(" ", s).strip()
