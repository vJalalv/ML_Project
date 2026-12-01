import re
import string

import nltk
from nltk.corpus import stopwords

nltk.download("stopwords", quiet=True)
STOPWORDS = set(stopwords.words("english"))


def remove_stopwords(text):
    return " ".join(w for w in text.split() if w not in STOPWORDS)


def remove_HTML_tags(text):
    return re.sub("<.*?>", "", text)


def remove_punctuation(text):
    for i in text:
        if i in string.punctuation:
            text = text.replace(i, "")
            text = text.strip()
    return text


def remove_numbers(text):
    return re.sub("\\d+", "", text)


def keep_letters(text):
    return re.sub(r"[^a-z\s]", " ", text)


def remove_extra_spaces(text):
    return re.sub("\\s+", " ", text).strip()


def clean_text(text):
    # IMPORTANT: must stay identical to the cleaning used in the notebook
    text = text.lower()
    text = remove_stopwords(text)
    text = remove_HTML_tags(text)
    text = remove_punctuation(text)
    text = remove_stopwords(text)
    text = remove_numbers(text)
    text = keep_letters(text)
    text = remove_extra_spaces(text)
    return text
