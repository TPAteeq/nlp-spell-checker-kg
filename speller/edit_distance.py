"""Weighted Damerau-Levenshtein (optimal string alignment) distance.

Plain Levenshtein treats every edit equally. Real typing errors are not
uniform (Kernighan, Church & Gale, 1990; Brill & Moore, 2000), so the costs
are weighted:

* substitution of keyboard-adjacent keys      0.5   (e.g. 'wprd' -> 'word')
* substitution vowel <-> vowel                0.7   (e.g. 'seperate')
* other substitutions                         1.0
* insertion / deletion of a doubled letter    0.5   (e.g. 'occured', 'untill')
* other insertion / deletion                  1.0
* transposition of adjacent letters           0.7   (e.g. 'teh', 'recieve')
* accent-only substitution                   0.3   (e.g. 'tension' -> 'tensión')

The back-trace also reports which edit operations explain the error, which
is shown in the UI ("insertion", "deletion", "substitution", "transposition").
"""

KEYBOARD_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
VOWELS = set("aeiouáéíóúü")


def _build_adjacency():
    pos = {}
    for r, row in enumerate(KEYBOARD_ROWS):
        for c, ch in enumerate(row):
            pos[ch] = (r, c + 0.5 * r)       # stagger rows like a real keyboard
    adj = {}
    for a, (ra, ca) in pos.items():
        adj[a] = {b for b, (rb, cb) in pos.items()
                  if a != b and abs(ra - rb) <= 1 and abs(ca - cb) <= 1.0}
    return adj


ADJACENT = _build_adjacency()

COST_INS_DEL = 1.0
COST_DOUBLE = 0.5
COST_SUB = 1.0
COST_SUB_ADJ = 0.5
COST_SUB_VOWEL = 0.7
COST_TRANSPOSE = 0.7
COST_ACCENT = 0.3        # missing/wrong diacritic, e.g. 'hipertension' -> 'hipertensión'


def _strip_accent(c):
    import unicodedata
    return unicodedata.normalize("NFKD", c)[0]


def sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if _strip_accent(a) == _strip_accent(b):
        return COST_ACCENT
    if b in ADJACENT.get(a, ()):
        return COST_SUB_ADJ
    if a in VOWELS and b in VOWELS:
        return COST_SUB_VOWEL
    return COST_SUB


def _indel_cost(s: str, i: int) -> float:
    """Cost of inserting/deleting s[i]; cheaper if it duplicates a neighbour."""
    ch = s[i]
    if (i > 0 and s[i - 1] == ch) or (i + 1 < len(s) and s[i + 1] == ch):
        return COST_DOUBLE
    return COST_INS_DEL


def weighted_distance(src: str, tgt: str, with_ops: bool = False):
    """Distance turning the observed (misspelled) `src` into the candidate `tgt`.

    Returns a float, or (float, ops) when with_ops=True where ops is a list of
    (operation, detail) tuples.
    """
    s, t = src.lower(), tgt.lower()
    n, m = len(s), len(t)
    d = [[0.0] * (m + 1) for _ in range(n + 1)]
    bt = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = d[i - 1][0] + _indel_cost(s, i - 1)
        bt[i][0] = "del"
    for j in range(1, m + 1):
        d[0][j] = d[0][j - 1] + _indel_cost(t, j - 1)
        bt[0][j] = "ins"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best, op = d[i - 1][j - 1] + sub_cost(s[i - 1], t[j - 1]), "sub"
            v = d[i - 1][j] + _indel_cost(s, i - 1)          # extra char typed
            if v < best:
                best, op = v, "del"
            v = d[i][j - 1] + _indel_cost(t, j - 1)          # char omitted
            if v < best:
                best, op = v, "ins"
            if (i > 1 and j > 1 and s[i - 1] == t[j - 2] and s[i - 2] == t[j - 1]
                    and s[i - 1] != s[i - 2]):
                v = d[i - 2][j - 2] + COST_TRANSPOSE
                if v < best:
                    best, op = v, "trans"
            d[i][j], bt[i][j] = best, op
    if not with_ops:
        return d[n][m]

    ops, i, j = [], n, m
    while i > 0 or j > 0:
        op = bt[i][j]
        if op == "sub":
            if s[i - 1] != t[j - 1]:
                ops.append(("substitution", f"{s[i-1]}->{t[j-1]}"))
            i, j = i - 1, j - 1
        elif op == "del":
            ops.append(("insertion", f"extra '{s[i-1]}'"))   # user inserted a char
            i -= 1
        elif op == "ins":
            ops.append(("deletion", f"missing '{t[j-1]}'"))  # user deleted a char
            j -= 1
        elif op == "trans":
            ops.append(("transposition", f"{s[i-2:i]}->{t[j-2:j]}"))
            i, j = i - 2, j - 2
        else:
            break
    ops.reverse()
    return d[n][m], ops


def lexical_similarity(src: str, tgt: str, dist: float = None) -> float:
    """Normalised similarity in [0, 1]: 1 - distance / max length."""
    if dist is None:
        dist = weighted_distance(src, tgt)
    return max(0.0, 1.0 - dist / max(len(src), len(tgt), 1))
