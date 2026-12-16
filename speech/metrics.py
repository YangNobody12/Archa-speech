"""Word and character errors."""
import re


def cer(ref, hyp):
    """Character error rate, ignoring case, spaces and punctuation."""
    clean = lambda s: re.sub(r"[^a-zก-๎0-9]", "", s.lower())
    ref, hyp = clean(ref), clean(hyp)
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1], len(ref)


def words(text):
    return re.sub(r"[^a-z' ]", " ", text.lower()).split()


def edits(ref, hyp):
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]
