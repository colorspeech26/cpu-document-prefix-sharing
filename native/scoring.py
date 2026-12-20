"""SQuAD-style normalization and overlap, extracted from the archived scorer."""
import re, string
from collections import Counter

def norm(s):
    s=''.join(c for c in s.lower() if c not in string.punctuation)
    s=re.sub(r'\b(a|an|the)\b',' ',s)
    return ' '.join(s.split())

def f1(s,g):
    a=norm(s).split();b=norm(g).split()
    if not a or not b:return float(a==b)
    z=sum((Counter(a)&Counter(b)).values())
    return 2*z/(len(a)+len(b))
