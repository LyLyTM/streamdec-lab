"""Exact small-scale simulation of code-agnostic streaming QEC decoding.

Reconstruction (abstract-only) of the mechanisms behind a sparse-event
streaming neural decoder:

* A CSS code is given by detector rows ``Hz`` (which see X errors) and
  X-stabiliser rows ``Hx``.  An error ``e`` (bitmask) has syndrome
  ``Hz e``; a correction succeeds iff the residual ``e + c`` lies in the
  row space of ``Hx``.  Logical classes are cosets of that row space
  inside ``ker Hz``.
* Decoders compared exactly (rational probabilities, full enumeration):
  coset-MAP (optimal), minimum-weight correction (uncorrelated MWPM
  surrogate), MAP under a mismatched noise model, and majority-vote
  ensembles of per-syndrome class choices.
* Noise models: i.i.d. flips, and i.i.d. flips plus independent
  pair-flip ("hook") mechanisms on a disjoint pairing of qubits.
* Sparse-event cost: exact first/second moments of the number of
  firing detectors per round, dense scan vs sparse event processing,
  quadratic attention vs linear state-space cost proxies.
* Streaming window decoder for the repetition code: the decoder keeps
  only the last ``W`` observed syndromes and makes the optimal decision
  given that memory; evaluated exactly with rational DP.  A latency
  variant must decide ``L`` rounds before the end.
"""

from collections import defaultdict
from fractions import Fraction


# ---------------------------------------------------------------- GF(2)

def gf2_rank(rows):
    piv = {}
    for x in rows:
        while x:
            b = x.bit_length() - 1
            if b in piv:
                x ^= piv[b]
            else:
                piv[b] = x
                break
    return len(piv)


def rowspace_basis(rows):
    """Row-echelon basis (distinct leading bits) of the span of rows."""
    piv = {}
    for x in rows:
        while x:
            b = x.bit_length() - 1
            if b in piv:
                x ^= piv[b]
            else:
                piv[b] = x
                break
    return sorted(piv.values(), key=lambda v: -v.bit_length())


def canonical_coset(e, basis):
    """Representative of e modulo span(basis): clear every leading bit."""
    x = e
    for b in basis:
        lb = b.bit_length() - 1
        if (x >> lb) & 1:
            x ^= b
    return x


def syndrome(Hz, e):
    s = 0
    for i, row in enumerate(Hz):
        if bin(e & row).count("1") & 1:
            s |= 1 << i
    return s


# ------------------------------------------------------------------ codes

def repetition_code(d):
    """[[d,1,d]] repetition code; X errors, no X stabilisers."""
    return d, [(1 << i) | (1 << (i + 1)) for i in range(d - 1)], []


def toric_code(L):
    """Toric code on an L x L torus: n = 2L^2, k = 2.

    Qubits are edges; Hz rows are plaquettes, Hx rows are stars.
    """
    def h(x, y):
        return (y % L) * L + (x % L)

    def v(x, y):
        return L * L + (y % L) * L + (x % L)

    Hz = []
    Hx = []
    for y in range(L):
        for x in range(L):
            Hz.append((1 << h(x, y)) | (1 << v(x + 1, y))
                      | (1 << h(x, y + 1)) | (1 << v(x, y)))
            Hx.append((1 << h(x, y)) | (1 << h(x - 1, y))
                      | (1 << v(x, y)) | (1 << v(x, y - 1)))
    return 2 * L * L, Hz, Hx


def bb_code(l, m, a_terms, b_terms):
    """Bivariate bicycle code: Hx = [A | B], Hz = [B^T | A^T].

    Terms are (i, j) exponents of x^i y^j on an l x m torus.
    """
    N = l * m

    def rows(terms, transpose):
        out = []
        for j in range(m):
            for i in range(l):
                r = 0
                for a, b in terms:
                    if transpose:
                        r |= 1 << (((j - b) % m) * l + ((i - a) % l))
                    else:
                        r |= 1 << (((j + b) % m) * l + ((i + a) % l))
                out.append(r)
        return out

    A, B = rows(a_terms, False), rows(b_terms, False)
    At, Bt = rows(a_terms, True), rows(b_terms, True)
    Hx = [A[r] | (B[r] << N) for r in range(N)]
    Hz = [Bt[r] | (At[r] << N) for r in range(N)]
    return 2 * N, Hz, Hx


def bb72_code():
    """The [[72,12,6]] bivariate bicycle code (l=12, m=6)."""
    return bb_code(12, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)])


def logical_qubits(n, Hz, Hx):
    return n - gf2_rank(Hz) - gf2_rank(Hx)


# ------------------------------------------------------------ noise models

def iid_weights(n, p):
    """Integer weights proportional to i.i.d. flip probabilities."""
    a, b = p.numerator, p.denominator
    table = [(b - a) ** (n - w) * a ** w for w in range(n + 1)]
    return lambda e: table[bin(e).count("1")]


def pair_correlated_weights(n, pairs, p, q):
    """Integer weights for single flips (p) plus pair flips (q).

    ``pairs`` must be disjoint; qubits outside every pair only flip
    singly.  Mechanisms are independent, so weights factorise.
    """
    paired = set()
    for a_, b_ in pairs:
        assert a_ not in paired and b_ not in paired
        paired.add(a_)
        paired.add(b_)
    singles = [i for i in range(n) if i not in paired]
    a, b = p.numerator, p.denominator
    c, d = q.numerator, q.denominator
    local = {
        0: (b - a) ** 2 * (d - c) + a ** 2 * c,
        3: a ** 2 * (d - c) + (b - a) ** 2 * c,
        1: a * (b - a) * d,
        2: a * (b - a) * d,
    }

    def weight(e):
        w = 1
        for x, y in pairs:
            w *= local[((e >> x) & 1) | (((e >> y) & 1) << 1)]
        for i in singles:
            w *= a if (e >> i) & 1 else (b - a)
        return w

    return weight


def corner_pairs(L):
    """Disjoint hook pairs for the toric code: h(x,y) with v(x,y)."""
    return [(y * L + x, L * L + y * L + x)
            for y in range(L) for x in range(L)]


# ---------------------------------------------------------------- decoders

def class_weights(n, Hz, Hx, weight_of_e):
    """groups[syndrome][logical class] = total integer weight."""
    basis = rowspace_basis(Hx)
    groups = defaultdict(lambda: defaultdict(int))
    for e in range(1 << n):
        w = weight_of_e(e)
        if w:
            groups[syndrome(Hz, e)][canonical_coset(e, basis)] += w
    return groups


def failure_of_choice(groups, choice):
    """Exact logical failure probability (Fraction) of a choice map."""
    fail = 0
    total = 0
    for syn, classes in groups.items():
        tot = sum(classes.values())
        total += tot
        fail += tot - classes.get(choice[syn], 0)
    return Fraction(fail, total)


def map_choice(groups):
    return {syn: max(classes, key=lambda c: classes[c])
            for syn, classes in groups.items()}


def minweight_choices(n, Hz, Hx):
    """Per syndrome: (lexicographically smallest min-weight class,
    list of classes of all min-weight corrections)."""
    basis = rowspace_basis(Hx)
    best = {}
    for e in range(1 << n):
        syn = syndrome(Hz, e)
        w = bin(e).count("1")
        if syn not in best or w < best[syn][0]:
            best[syn] = (w, [e])
        elif w == best[syn][0]:
            best[syn][1].append(e)
    lex = {}
    ties = {}
    for syn, (w, cs) in best.items():
        lex[syn] = canonical_coset(min(cs), basis)
        ties[syn] = [canonical_coset(c, basis) for c in cs]
    return lex, ties


def minweight_failure(groups, n, Hz, Hx, random_ties=False):
    lex, ties = minweight_choices(n, Hz, Hx)
    if not random_ties:
        return failure_of_choice(groups, lex)
    fail = Fraction(0)
    total = 0
    for syn, classes in groups.items():
        tot = sum(classes.values())
        total += tot
        succ = sum(classes.get(c, 0) for c in ties[syn]) / len(ties[syn])
        fail += tot - succ
    return fail / total


def ensemble_choice(choices):
    """Majority vote over per-syndrome class choices (ties: first)."""
    out = {}
    for syn in choices[0]:
        votes = defaultdict(int)
        first_seen = {}
        for idx, ch in enumerate(choices):
            votes[ch[syn]] += 1
            first_seen.setdefault(ch[syn], idx)
        out[syn] = min(votes, key=lambda c: (-votes[c], first_seen[c]))
    return out


# ------------------------------------------------------- sparse event cost

def event_moments(Hz, p, q):
    """Exact (E[k], E[k^2]) for firing detectors in one round.

    Detector i fires iff parity of fresh data flips on its support
    (rate p per qubit) XOR its two measurement errors (rate q each)
    is 1.  With a = 1-2p and b = (1-2q)^2:
      P(d_i = 1)        = (1 - b a^|r_i|) / 2
      P(d_i = d_j = 1)  = (1 - b a^|r_i| - b a^|r_j|
                             + b^2 a^|r_i xor r_j|) / 4
    """
    a = 1 - 2 * p
    b = (1 - 2 * q) ** 2
    weights = [bin(r).count("1") for r in Hz]
    ek = sum((1 - b * a ** w) / 2 for w in weights)
    ek2 = ek
    m = len(Hz)
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            wx = bin(Hz[i] ^ Hz[j]).count("1")
            ek2 += (1 - b * a ** weights[i] - b * a ** weights[j]
                    + b * b * a ** wx) / 4
    return ek, ek2


# --------------------------------------------------- streaming window DP

def readout_only_failure(d, W, T, p, q):
    """Exact failure if the decoder only reads out at the end.

    Repetition code, T rounds, no corrections during the experiment;
    at readout the decoder has the last W observed syndromes plus a
    final perfect syndrome.  The error entering the window has
    independent Bernoulli(r) components, r = (1-(1-2p)^(T-W))/2.
    """
    n, Hz, _ = repetition_code(d)
    m = len(Hz)
    r = (1 - (1 - 2 * p) ** (T - W)) / 2 if T > W else Fraction(0)
    flips = [(f, p ** bin(f).count("1") * (1 - p) ** (n - bin(f).count("1")))
             for f in range(1 << n)]
    meas = [(g, q ** bin(g).count("1") * (1 - q) ** (m - bin(g).count("1")))
            for g in range(1 << m)]
    syns = [syndrome(Hz, e) for e in range(1 << n)]
    dp = {}
    for e in range(1 << n):
        w = bin(e).count("1")
        dp[(e, ())] = r ** w * (1 - r) ** (n - w)
    for _ in range(W):
        ndp = defaultdict(Fraction)
        for (e, mem), pr in dp.items():
            if not pr:
                continue
            for f, pf in flips:
                e2 = e ^ f
                s = syns[e2]
                base = pr * pf
                for g, pg in meas:
                    ndp[(e2, mem + (s ^ g,))] += base * pg
        dp = ndp
    groups = defaultdict(lambda: defaultdict(Fraction))
    for (e, mem), pr in dp.items():
        groups[(mem, syns[e])][e] += pr
    return sum(sum(c.values()) - max(c.values()) for c in groups.values())


def stream_failure(d, W, T, p, q, policy="map"):
    """Failure of a streaming decoder that corrects every round.

    Repetition code, T rounds of phenomenological noise.  The decoder
    remembers the last W observed syndromes and after each round
    applies a correction: ``map`` = most likely residual given the
    memory (posterior from the exact joint distribution), ``minweight``
    = minimum-weight correction of the current syndrome, ``none`` =
    never correct.  At the end a final perfect syndrome is given and
    the optimal decision for the remaining memory is made.

    With Fraction p, q the result is an exact Fraction (small T);
    with float p, q it is a float (T = 120).  The distribution over
    (residual, memory) is propagated exactly either way.
    """
    n, Hz, _ = repetition_code(d)
    m = len(Hz)
    E, B = 1 << n, 1 << m
    S = B ** W if W > 0 else 1
    syns = [syndrome(Hz, e) for e in range(E)]
    flip_p = [p ** bin(f).count("1") * (1 - p) ** (n - bin(f).count("1"))
              for f in range(E)]
    meas_p = [q ** bin(g).count("1") * (1 - q) ** (m - bin(g).count("1"))
              for g in range(B)]
    mincorr = {}
    for e in range(E):
        s = syns[e]
        if s not in mincorr or bin(e).count("1") < bin(mincorr[s]).count("1"):
            mincorr[s] = e
    # mem2 = shift[obs][mem]: drop oldest syndrome, append obs
    shift = [[(mem // B + obs * B ** (W - 1)) if W > 0 else 0
              for mem in range(S)] for obs in range(B)]
    dp = [0] * (E * S)
    dp[0] = 1
    for _ in range(T):
        # fresh data flips: dp1[e2][mem] = sum_f dp[e2^f][mem] flip_p[f]
        dp1 = [0] * (E * S)
        for e in range(E):
            base = e * S
            for f in range(E):
                pf = flip_p[f]
                if pf:
                    dst = (e ^ f) * S
                    for mem in range(S):
                        pr = dp[base + mem]
                        if pr:
                            dp1[dst + mem] += pr * pf
        # noisy syndrome observation appended to memory
        ndp = [0] * (E * S)
        for e2 in range(E):
            base = e2 * S
            for g in range(B):
                pg = meas_p[g]
                if not pg:
                    continue
                sh = shift[syns[e2] ^ g]
                for mem in range(S):
                    pr = dp1[base + mem]
                    if pr:
                        ndp[base + sh[mem]] += pr * pg
        dp = ndp
        if policy == "map":
            corr = [max(range(E), key=lambda e: dp[e * S + mem])
                    for mem in range(S)]
        elif policy == "minweight":
            corr = [mincorr[(mem // B ** (W - 1)) % B] if W > 0 else 0
                    for mem in range(S)]
        elif policy == "none":
            corr = [0] * S
        else:
            raise ValueError(policy)
        ndp = [0] * (E * S)
        for e in range(E):
            base = e * S
            for mem in range(S):
                pr = dp[base + mem]
                if pr:
                    ndp[(e ^ corr[mem]) * S + mem] += pr
        dp = ndp
    fail = 0
    for mem in range(S):
        for s in range(B):
            vals = [dp[e * S + mem] for e in range(E) if syns[e] == s]
            if vals:
                fail += sum(vals) - max(vals)
    return fail
