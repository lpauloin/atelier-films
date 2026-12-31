"""intro.py: the opening alone, up to the first photos of Kathmandu"""
import voyage
def film(): c = voyage.film()[:2]; c[1].shots = c[1].shots[:4]; c[1].end = 2.; return c
