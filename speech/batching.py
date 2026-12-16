"""Batches of similar length."""
import random


def length_batches(samples, size):
    """Random batches of similar length, to waste less on padding."""
    samples = random.sample(samples, len(samples))
    chunk = size * 50
    ordered = [x for i in range(0, len(samples), chunk)
               for x in sorted(samples[i:i + chunk], key=lambda s: len(s[0]) + len(s[1]))]
    batches = [ordered[i:i + size] for i in range(0, len(ordered), size)]
    random.shuffle(batches)
    return batches
