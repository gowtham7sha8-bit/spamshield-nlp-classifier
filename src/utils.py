"""
Shared utility functions for SpamShield NLP Classifier.
"""

import re


def clean_text(text):
    """
    Clean input text for classification:
    - Lowercase
    - Strip punctuation and digits
    - Collapse whitespace
    """
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)   # remove punctuation
    text = re.sub(r'\d+', '', text)        # remove digits
    text = re.sub(r'\s+', ' ', text).strip()  # collapse whitespace
    return text
