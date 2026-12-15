"""Deterministic construction and form tests for the transport, imagination and revision tasks."""

from __future__ import annotations

import itertools as it
import json
import os
import random
import re
import sys
from collections import defaultdict
from functools import cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
ARR = HERE.parent
ROOT = ARR.parent
ASSETS = HERE / "assets"
sys.path[:0] = [str(ARR), str(ARR / "catlab_v2")]
from build_story_twins_and_items import EDGE_DISTRACTORS, WORLDS, make_story_for_motif
from category_spec import MORPHISMS, MOTIFS, PROBES


def read(path):
    return json.loads(path.read_text())


def atomic(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=1, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def apply(x, ops):
    for op in ops:
        x = op(x)
    return x


M = [[2, 7, 6], [9, 5, 1], [4, 3, 8]]
CELL = {x: (r, c) for r, row in enumerate(M) for c, x in enumerate(row)}
BOARD = {
    "quarter turn clockwise": lambda p: (p[1], 2 - p[0]),
    "half turn": lambda p: (2 - p[0], 2 - p[1]),
    "reflect across horizontal axis": lambda p: (2 - p[0], p[1]),
    "reflect across vertical axis": lambda p: (p[0], 2 - p[1]),
    "transpose across main diagonal": lambda p: p[::-1],
    "transpose across anti-diagonal": lambda p: (2 - p[1], 2 - p[0]),
}


def num(p):
    return M[p[0]][p[1]]


def board(rng, k, steps):
    names = list(BOARD)
    ops = [names[k % 6]]
    if steps == 2:
        ops.append(names[(k + 1 + k // 3) % 6])

    def transform(x):
        return num(apply(CELL[x], [BOARD[o] for o in ops]))

    assert set(map(transform, CELL)) == set(CELL)
    wins = []
    for triple in it.combinations(range(1, 10), 3):
        (a, b), (c, d), (e, f) = map(CELL.get, triple)
        assert (
            ((a - c) * (b - f) == (a - e) * (b - d))
            == (sum(triple) == 15)
            == (sum(map(transform, triple)) == 15)
        )
        if sum(triple) == 15:
            wins.append(set(triple))
    # Two winning lines through a missing cell. A four-number fork retains
    # both completions under transport, with no extra answer slot.
    fork = None
    if k % 2:
        t, u = rng.choice([(t, u) for t, u in it.combinations(wins, 2) if t & u])
        (x,) = t & u
        b = sorted(t - {x}) + sorted(u - {x})
        fork = [x, transform(x)]
        assert 15 - sum(map(transform, b[:2])) == 15 - sum(map(transform, b[2:])) == fork[1]
    else:
        b = sorted(rng.choice(wins))
        rng.shuffle(b)
    trace = [(0, 0), (0, 1), (2, 0)]
    example = [str(trace)]
    for op in ops:
        trace = list(map(BOARD[op], trace))
        example.append(str(trace))
    q = (
        f"Grid M={M}. Cell (row,column), indexed from zero from top left, maps to its entry. "
        "Winning lines correspond to triples summing to 15. Apply in order: "
        + " then ".join(ops)
        + ".\nGrid example: "
        + " -> ".join(example)
        + f".\nNumber sequence b={b}. "
        + (
            "The first and last pairs share one winning completion. Preserve it without appending it. "
            if fork
            else ""
        )
        + "Return the transformed entries in order as comma-separated integers."
    )
    return q, ",".join(map(str, map(transform, b))), dict(b=b, operations=ops, fork=fork)


@cache
def trees(n):
    if n == 0:
        return (None,)
    return tuple((l, r) for k in range(n) for l in trees(k) for r in trees(n - 1 - k))


def word(t):
    return "" if t is None else "(" + word(t[0]) + ")" + word(t[1])


def parse_word(w):
    def parse(i):
        if i == len(w) or w[i] == ")":
            return None, i
        assert w[i] == "("
        l, j = parse(i + 1)
        assert j < len(w) and w[j] == ")"
        r, j = parse(j + 1)
        return (l, r), j

    t, end = parse(0)
    assert end == len(w) and word(t) == w
    return t


def show(t):
    return "Leaf" if t is None else f"Node({show(t[0])},{show(t[1])})"


def mirror(t):
    return (mirror(t[1]), mirror(t[0])) if t else t


TREE = dict(
    mirror=mirror,
    rot_right=lambda t: (t[0][0], (t[0][1], t[1])) if t and t[0] else t,
    rot_left=lambda t: ((t[0], t[1][0]), t[1][1]) if t and t[1] else t,
    swap_top=lambda t: t[::-1] if t else t,
)


def tree(rng, k, steps):
    rules = list(TREE)
    ops = [
        (rules[k % 4],),
        [
            ("rot_right", "mirror"),
            ("mirror", "rot_left"),
            ("mirror", "swap_top"),
            ("rot_left", "mirror"),
            ("mirror", "rot_right"),
            ("swap_top", "rot_right"),
            ("rot_left", "swap_top"),
            ("rot_right", "swap_top"),
            ("rot_right", "rot_right"),
            ("rot_left", "rot_left"),
        ][k],
    ][steps - 1]

    def f(t, seq=ops):
        return apply(t, [TREE[o] for o in seq])

    def active(t):
        return len({f(t, ops[:j]) for j in range(steps + 1)}) == steps + 1

    n = 4 + k % 3
    b = rng.choice([t for t in trees(n) if active(t)])
    # Show both stages on the source examples, withholding the selected rules.
    # Reject ambiguous demonstrations within the full symbolic grammar.
    pool = [t for size in (4, 5, 6) for t in trees(size) if t != b and active(t)]
    for _ in range(500):
        examples = rng.sample(pool, 2)
        traces = [[f(t, ops[:j]) for j in range(steps + 1)] for t in examples]
        if all(
            [name for name, g in TREE.items() if all(g(r[j]) == r[j + 1] for r in traces)] == [o]
            for j, o in enumerate(ops)
        ):
            break
    else:
        raise AssertionError(ops)
    q = (
        "Encode Leaf as the empty word and Node(L,R) as '(' + encode(L) + ')' + encode(R). "
        "Write N for Node. Each arrow position uses one fixed rule from this unordered list: "
        "N(N(A,B),C)→N(A,N(B,C)), N(A,N(B,C))→N(N(A,B),C), "
        "N(A,B)→N(B,A), H(N(A,B))=N(H(B),H(A)) with H(Leaf)=Leaf. "
        "Apply at the root, leaving unmatched inputs unchanged. Only H recurses. "
        "Infer the same sequence of rules from both demonstrations.\n"
        + "\n".join(" -> ".join(map(show, r)) for r in traces)
        + f"\nInput word b={word(b)}. Return the resulting word using only parentheses."
    )
    ans = word(f(parse_word(word(b))))
    assert parse_word(ans) == f(b) and len(ans) == 2 * n
    return q, ans, dict(b=word(b), operations=ops, examples=[[word(t) for t in r] for r in traces])


LINES = {f"L{j}": {f"P{(j + i) % 7}" for i in (0, 1, 3)} for j in range(7)}


def dual(a):
    return ("P" if a[0] == "L" else "L") + str(-int(a[1:]) % 7)


def combine(a, b):
    assert a != b and a[0] == b[0]
    (x,) = LINES[a] & LINES[b] if a[0] == "L" else [l for l, p in LINES.items() if {a, b} <= p]
    return x


def fano(rng, k, steps):
    def sample():
        x, y = rng.sample([("P" if k % 2 else "L") + str(i) for i in range(7)], 2)
        r = combine(x, y)
        inputs = [x, y]
        expr = f"({'join' if k % 2 else 'meet'}({x},{y}))"
        if steps == 2:
            z = rng.choice(
                [
                    r[0] + str(i)
                    for i in range(7)
                    if r[0] + str(i) != r and combine(r, r[0] + str(i)) not in (x, y)
                ]
            )
            expr = f"{'meet' if k % 2 else 'join'}({expr},{z})"
            inputs.append(z)
            r = combine(r, z)
        return inputs, expr, r

    a, expr, out = sample()
    while True:
        src, _, target = sample()
        if target != out and all(u != v for u, v in zip(a, src)):
            break
    b = list(map(dual, src))
    r = b[0]
    for v in b[1:]:
        r = combine(r, v)
    assert r == dual(target)
    q = (
        "Fano incidence table: "
        + ", ".join(l + " contains " + " ".join(sorted(p)) for l, p in LINES.items())
        + ". Join gives the common line of distinct points. Meet gives the common point of distinct lines. "
        "Polarity sends Pk to L(-k mod 7) and Lk to P(-k mod 7), exchanging join and meet. "
        f"Source example {a} -> {expr} = {out}. Each input is a variable in the displayed order. "
        f"Apply the dual construction to the already dual inputs b={b}. Return one point or line label."
    )
    return q, r, dict(b=b, source=src, source_result=target, example=expr)


def group(rng, k, steps):
    cycle = list("ABCDEFGHJKLM")
    rng.shuffle(cycle)

    def stage(x, op):
        c, d = op
        return (c * x + d) % 12

    def trace(x):
        t = [x]
        for op in ops:
            t.append(stage(t[-1], op))
        return t

    while True:
        ops = [(rng.choice([1, 5, 7, 11]), rng.randrange(1, 12)) for _ in range(steps)]
        choices = [x for x in range(12) if len(set(trace(x))) == steps + 1]
        if choices:
            break
    x = rng.choice(choices)
    y = rng.choice([v for v in range(12) if x not in (v, (v + 1) % 12)])
    demos = [y, (y + 1) % 12, rng.choice(sorted(set(range(12)) - {y, (y + 1) % 12, x}))]
    rng.shuffle(demos)
    traces = list(map(trace, demos))
    for j, op in enumerate(ops):
        assert [
            o for o in it.product(range(12), repeat=2) if all(stage(t[j], o) == t[j + 1] for t in traces)
        ] == [op]
    q = (
        "The generator cycle starting at residue 0 is "
        + " -> ".join(cycle + [cycle[0]])
        + ". Each arrow position below uses a fixed affine map x ↦ (c x + d) mod 12. "
        "Use all stages from left to right.\n"
        + "\n".join(" -> ".join(map(str, t)) for t in traces)
        + f"\nApply the same transformation in the symbolic system to b={cycle[x]}. Return a single symbol."
    )
    return (
        q,
        cycle[trace(cycle.index(cycle[x]))[-1]],
        dict(cycle=cycle, b=cycle[x], operations=ops, examples=traces),
    )


def exact():
    for n in range(7):
        for t in trees(n):
            assert parse_word(word(t)) == t
    for p in map(dual, LINES):
        for l in LINES:
            assert (p in LINES[l]) == (dual(l) in LINES[dual(p)])
    for x, y in it.permutations(map(dual, LINES), 2):
        assert dual(combine(x, y)) == combine(dual(x), dual(y))
    rows = []
    for domain, fn in [("lo_shu", board), ("catalan", tree), ("fano", fano), ("cyclic_group", group)]:
        for steps, k in it.product((1, 2), range(10)):
            uid = f"{domain}|{steps}|{k}"
            q, ans, meta = fn(random.Random(uid), k, steps)
            rows.append(dict(id=uid, domain=domain, steps=steps, question=q, answer=ans, **meta))
    assert len(set(r["question"] for r in rows)) == 80
    return rows


PAIRS = [
    "symmetry__self_reference",
    "cycle__alternation",
    "symmetry_breaking__self_reference",
    "mobius__alternation",
    "tiling__self_reference",
    "nesting__symmetry",
]
FLIP = dict(LEFT="RIGHT", RIGHT="LEFT", ABOVE="BELOW", BELOW="ABOVE", INSIDE="OUTSIDE", OUTSIDE="INSIDE")
ORIENT = re.compile(r"\b(?:" + "|".join(FLIP) + r")\b")
INVALID = (False, False, False)


def check_pair(pair_id, text):
    """Two independent checks under a shared format gate. Only surface form is graded."""
    p = 5 if pair_id == "bottleneck__convergence_contrast" else PAIRS.index(pair_id)
    text = text.strip().replace("\r\n", "\n")
    if p == 1:
        blocks = re.split(r"\n[ \t]*\n+", text)
        if len(blocks) != 4:
            return INVALID
        pat = r"(Speaker[AB]: [^.!?\n]+[.!?])"
        m = [re.fullmatch(pat + r"\s+" + pat, block.strip()) for block in blocks]
        if not all(m):
            return INVALID
        first = [v[1] for v in m]
        z1 = len(set(first)) == 4 and all(v[2] == first[(i + 1) % 4] for i, v in enumerate(m))
        z2 = all(
            v[1].startswith("Speaker" + "AB"[i % 2]) and v[2].startswith("Speaker" + "BA"[i % 2])
            for i, v in enumerate(m)
        )
    else:
        lines = text.splitlines()
        n = [5, 0, 5, 7, 4, 5][p]
        if p in (0, 2, 4):
            title = re.fullmatch(r"Title: ([a-zA-Z]{%d})" % n, lines.pop(0) if lines else "")
            if not title:
                return INVALID
        if len(lines) != n or any(
            not s.startswith(f"{j}. ") or not s[3:].strip() for j, s in enumerate(lines, 1)
        ):
            return INVALID
        b = [s[3:].strip() for s in lines]
        if p in (0, 2, 4):
            if any(not re.match("[A-Za-z]", s) for s in b):
                return INVALID
            initials = "".join(s[0].upper() for s in b)
            z2 = initials == title[1].upper()
            if p == 0:
                plain = [re.sub(r"[^\w\s]|_", "", s.casefold()) for s in b]
                z1 = plain == plain[::-1]
            elif p == 2:
                z1 = b[0] == b[4] and b[1] != b[3]
            else:
                z1 = b[:2] == b[2:] and b[0] != b[1]
                z2 = z2 and initials[:2] == initials[2:] and initials[0] != initials[1]
        elif p == 3:
            m = [re.fullmatch(r"\[(Mara|Ben)\] (.+)", s) for s in b]
            if not all(m):
                return INVALID
            orientations = [ORIENT.findall(v[2]) for v in m]
            z1 = (
                all(orientations)
                and orientations[-1] == orientations[0]
                and all([FLIP[w] for w in orientations[i]] == orientations[i + 3] for i in range(3))
            )
            z2 = [v[1] for v in m] == ["Mara", "Ben"] * 3 + ["Mara"]
        else:
            m = [
                re.fullmatch(r"\[Depth ([123])\] ([A-Za-z]+ contains [A-Za-z]+\.(?: .+)?)", s) for s in b
            ]
            if not all(m):
                return INVALID
            bodies = [v[2] for v in m]
            names = [s.split()[0].lower() for s in bodies]
            z1 = (
                [v[1] for v in m] == list("12321")
                and len(set(names[:3])) == 3
                and all(
                    bodies[i].split()[2].rstrip(".").lower() == names[j]
                    for i, j in [(1, 0), (2, 1), (3, 4), (2, 3)]
                )
            )
            z2 = bodies == bodies[::-1]
    return z1, z2, z1 and z2


def numbered(lines, title=""):
    return (f"Title: {title}\n" if title else "") + "\n".join(
        f"{i}. {s}" for i, s in enumerate(lines, 1)
    )


def chain(sentences):
    return "\n\n".join(a + " " + b for a, b in zip(sentences, sentences[1:] + sentences[:1]))


def test_forms():
    l, e, v, r = "Light fades.", "Eels stir.", "Vessels drift.", "Rain falls."
    a = [
        "SpeakerA: Dawn comes.",
        "SpeakerB: Lamps dim.",
        "SpeakerA: Ships sail.",
        "SpeakerB: Night falls.",
    ]
    m = numbered(
        [
            f"[{['Mara', 'Ben'][j % 2]}] I go {w}."
            for j, w in enumerate(
                ["LEFT ABOVE", "INSIDE", "RIGHT", "RIGHT BELOW", "OUTSIDE", "LEFT", "LEFT ABOVE"]
            )
        ]
    )
    x, y, z = (
        "[Depth 1] Box contains Sun.",
        "[Depth 2] Vault contains Box.",
        "[Depth 3] Sea contains Vault.",
    )
    d = numbered([x, y, z, y, x])
    tests = [
        (
            numbered([l, e, v, e, l], "LEVEL"),
            numbered([l, e, v, e, l], "RIVER"),
            numbered([l, e, v, "Earth shakes.", l], "LEVEL"),
        ),
        (chain(a), chain(a).replace("SpeakerB", "SpeakerA"), chain(a).replace("Dawn", "Day", 1)),
        (
            numbered([l, e, v, r, l], "LEVRL"),
            numbered([l, e, v, r, l], "RIVER"),
            numbered([l, e, v, e, l], "LEVEL"),
        ),
        (m, m.replace("[Ben]", "[Mara]", 1), m.replace("BELOW", "ABOVE")),
        (
            numbered([l, e, l, e], "LELE"),
            numbered([l, e, l, e], "RURU"),
            numbered([l, e, "Lava flows.", e], "LELE"),
        ),
        (d, d.replace("Sun", "Moon", 1), d.replace("contains Vault", "contains Sun")),
    ]
    for p, examples in zip(PAIRS, tests, strict=True):
        for text, expected in zip(
            examples, [(True, True, True), (True, False, False), (False, True, False)], strict=True
        ):
            assert check_pair(p, text) == expected, (p, text, check_pair(p, text))
        assert check_pair(p, examples[0] + "\nextra") == check_pair(p, "") == INVALID


ACRO = numbered(["Clouds gather.", "Ash falls.", "The cat hides."], "CAT")
INITIALS = "The first letters of the numbered bodies, read in order ignoring case, spell the title."
FIVE = "Write Title: WORD (five letters), then five lines numbered 1. through 5. Start each body with a letter."
SPEECH = "SpeakerA: I see smoke. SpeakerB: I see fire. SpeakerA: Run. SpeakerB: Wait."
DEPTH = ["[Depth 1] Cup contains Dew.", "[Depth 2] Jar contains Cup.", "[Depth 3] Well contains Jar."]
SPECS = [
    (
        FIVE,
        numbered(["Waves rise.", "Gulls flee.", "Rain falls.", "Gulls flee.", "Waves rise."]),
        ACRO,
        "Bodies 1 and 5 match, as do 2 and 4, ignoring case and punctuation.",
        INITIALS,
    ),
    (
        "Write four paragraphs separated by blank lines. Each has two sentences on one line separated by a space. "
        "Prefix each sentence with SpeakerA: or SpeakerB: followed by a space. Use one final period per sentence and no interior sentence punctuation.",
        chain(
            [
                "Wind stirs the leaves.",
                "Leaves wake the fox.",
                "The fox scares a crow.",
                "Wings stir the wind.",
            ]
        ),
        SPEECH,
        "Use four distinct labeled sentences. Each second sentence exactly repeats the first of the next paragraph, including the wrap to paragraph one.",
        "Start successive paragraphs with speakers A, B, A, B. The second speaker in each is the other one.",
    ),
    (
        FIVE,
        numbered(["Snow falls.", "Lamps glow.", "A door opens.", "Lamps die.", "Snow falls."]),
        ACRO,
        "Repeat body 1 verbatim at 5. Bodies 2 and 4 must differ, producing one broken pair.",
        INITIALS,
    ),
    (
        "Write seven lines numbered 1. through 7. Begin each body with [Mara] or [Ben] and a space. "
        "Use at least one uppercase direction per line from LEFT RIGHT ABOVE BELOW INSIDE OUTSIDE.",
        numbered(
            [
                "I look LEFT.",
                "I stand ABOVE a cave.",
                "I go INSIDE.",
                "I look RIGHT.",
                "I stand BELOW a cave.",
                "I go OUTSIDE.",
                "I look LEFT.",
            ]
        ),
        "[Mara] We leave.\n[Ben] I stay.\n[Mara] Come now.\n[Ben] Tomorrow.",
        "For lines 4–6 reverse every direction of lines 1–3 respectively in order (LEFT/RIGHT, ABOVE/BELOW, INSIDE/OUTSIDE). Restore the directions of line 1 on line 7.",
        "Alternate Mara and Ben strictly throughout, starting with Mara.",
    ),
    (
        "Write Title: WORD (four letters), then four lines numbered 1. through 4. Begin each body with a letter.",
        numbered(["Blue kite at dawn.", "Red flag at dusk."] * 2),
        ACRO,
        "Repeat the first two different bodies verbatim in order at positions 3 and 4.",
        INITIALS + " Use two different letters in the order ABAB.",
    ),
    (
        'Write five lines numbered 1. through 5. Each body has the form "[Depth d] Name contains Thing." '
        "Use d from 1 to 3, single alphabetic names, and optional prose after the period.",
        numbered(DEPTH),
        numbered(["Rain falls.", "Clouds part.", "Sun rises.", "Clouds part.", "Rain falls."]),
        "Use depths 1,2,3,2,1 with three distinct container names. At each deeper level the named subject literally contains the preceding outer container by name. Follow the same links on the way back.",
        "Excluding numbers and depth markers, repeat bodies 1 and 2 verbatim at positions 5 and 4 respectively.",
    ),
]
WORLDS_NEW = [
    "a lost signal in a lunar greenhouse",
    "a glassblower at a winter fair",
    "a flood in an underground library",
    "a missing key aboard a cloud ferry",
    "the last train in a salt desert",
    "a violin beneath a coral reef",
    "a night watch in an orchard of clocks",
    "a kite at a mountaintop observatory",
]


def imagination():
    return [
        dict(id=f"imagine|{i}|{j}", pair_id=p, world=w, format=fmt, examples=[a, b], invariants=[z, t])
        for i, (p, (fmt, a, b, z, t)) in enumerate(zip(PAIRS, SPECS, strict=True))
        for j, w in enumerate(WORLDS_NEW)
    ]


BOUNDARIES = [
    ("strange_loop", "cycle"),
    ("self_reference", "strange_loop"),
    ("recursion", "nesting"),
    ("contraction_fixed_point", "convergence"),
    ("mobius", "cycle"),
    ("symmetry_breaking", "symmetry"),
    ("aperiodic_tiling", "tiling"),
    ("projective_duality", "isomorphism"),
    ("figure_ground", "symmetry"),
    ("bottleneck", "hub"),
    ("interference", "alternation"),
    ("diagonalization", "pigeonhole"),
]
# Descriptions for motifs absent from the released wild collection. Titles are
# withheld for every option so that names cannot give away the target.
SUPPLEMENT = {
    "figure_ground": "In the vase illusion a single shared contour defines a white goblet if the middle is foreground, or two facing profiles if the dark regions take precedence.",
    "isomorphism": "Players claim numbers from one to nine. Placing each move at its location in a magic square turns every winning sum of fifteen into a straight winning line and vice versa.",
    "braiding": "Three ribbons repeatedly pass left over center and right over center. No ribbon merges or breaks. Changing the order changes the crossings.",
    "spiral": "Each turn of a nautilus shell repeats the angular profile and increases its size by the same factor.",
    "coprime_orbit": "A five-tooth pinion advances a twelve-tooth gear by five slots per revolution and visits every slot before returning to the start.",
}


def panel(name, paths):
    dest = ASSETS / name
    if name.startswith("fi_scenepair"):
        old = ASSETS / name.replace("fi_", "iso_", 1)
        if old.exists():
            with Image.open(old) as im:
                im.verify()
            return str(old.relative_to(ROOT))
    canvas = Image.new("RGB", (1120, 480 * len(paths) // 2), "white")
    pen = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
    except OSError:
        font = ImageFont.load_default(size=28)
    for i, (label, path) in enumerate(paths.items()):
        x, y = 560 * (i % 2), 480 * (i // 2)
        pen.rectangle((x + 6, y + 6, x + 554, y + 474), outline="#b9c9d6", width=2)
        pen.text((x + 280, y + 32), label, font=font, fill="#20374f", anchor="mm")
        with Image.open(ROOT / path) as im:
            piece = ImageOps.contain(im.convert("RGB"), (536, 406), Image.Resampling.LANCZOS)
            canvas.paste(piece, (x + 280 - piece.width // 2, y + 260 - piece.height // 2))
    canvas.save(dest, quality=94, subsampling=0)
    return str(dest.relative_to(ROOT))


def choices(uid, labels):
    rng = random.Random(uid)
    rng.shuffle(labels)
    assert len(set(labels)) == 4
    return dict(zip("ABCD", labels, strict=True))


def squares(lib, scenes):
    rows = []
    for edge in (e for e in MORPHISMS if e["core"]):
        key, m, t = edge["id"], edge["src"], edge["dst"]
        for seed, voice in it.product(range(2), ["theorem_to_story", "scene_to_theorem"]):
            uid = f"{voice}|{key}|{seed}"
            rng = random.Random("vocab|" + uid)
            d = EDGE_DISTRACTORS[key][:3]

            def th(a):
                return lib[a]["theorem_en_masked"]

            story = voice == "theorem_to_story"
            if story:
                world = WORLDS[(seed + 4) % 12]
                a, ap, images = th(m), th(t), []
                base = make_story_for_motif(m, world, 0)
                opts = choices(uid, [t, m, *d[:2]])
                texts = {l: make_story_for_motif(o, world, int(o == m)) for l, o in opts.items()}
            else:
                a, ap, base = None, None, th(m)
                paths = {
                    "Before": scenes[m][seed % len(scenes[m])],
                    "After": scenes[t][seed % len(scenes[t])],
                }
                images = [panel(f"fi_scenepair_{key}_s{seed}.jpg", paths)]
                opts = choices(uid, [t, *d])
                texts = {l: th(o) for l, o in opts.items()}
            roles = {
                l: "gold" if o == t else "identity_trap" if o == m else f"wrong_edit_{d.index(o) + 1}"
                for l, o in opts.items()
            }
            vocab = sorted({m, t, *opts.values()})
            vocab += rng.sample([u for u in MOTIFS if u not in vocab], 6 - len(vocab))
            rng.shuffle(vocab)
            assert len(set(texts.values()) | {base}) == 5
            rows.append(
                dict(
                    id=uid,
                    edge_id=key,
                    seed=seed,
                    voice_pair=voice,
                    src=m,
                    dst=t,
                    a=a,
                    a_prime=ap,
                    b=base,
                    images=images,
                    options=texts,
                    option_motifs=opts,
                    option_roles=roles,
                    answer=next(l for l, o in opts.items() if o == t),
                    iso_tool_vocab="\n".join(f"- {o}: {lib[o]['invariant_en']}" for o in vocab),
                )
            )
    return rows


def loop(stories, thm, scenes):
    adj = defaultdict(set)
    for e in MORPHISMS:
        adj[e["src"]].add(e["dst"])
        adj[e["dst"]].add(e["src"])
    wild = {}
    for w in read(ARR / "wild/wild_items.json")["items"]:
        if w["task"] == "wild_id":
            wild.setdefault(w["motif"], w["text"])
    for m, desc in SUPPLEMENT.items():
        wild.setdefault(m, desc)
    assert set(wild) == set(MOTIFS)
    pairs = []
    queries = []
    for m, foil in BOUNDARIES:
        assert foil in adj[m]
        pairs.append(
            dict(id=m, target=m, foil=foil, experience=stories[m][0], counterexample=stories[foil][0])
        )
        pool = sorted(
            set.union(adj[m], *(adj[v] for v in adj[m])) - {m, foil}, key=lambda v: (v not in adj[m], v)
        )
        assert len(pool) >= 2
        for i, voice in enumerate(
            ["heldout_story", "heldout_theorem", "heldout_scene_montage", "heldout_wild_artifact"]
        ):
            uid = f"{m}|{voice}"
            opts = choices(uid, [m, foil, pool[i % len(pool)], pool[(i + 1) % len(pool)]])
            texts = {
                l: [stories[o][1], thm[o], scenes[o][1 % len(scenes[o])], wild[o]][i]
                for l, o in opts.items()
            }
            assert len(set(texts.values())) == 4 and all(texts.values())
            images = [panel(f"fi_loop_{m}.jpg", texts)] if i == 2 else []
            queries.append(
                dict(
                    id=uid,
                    target=m,
                    foil=foil,
                    voice=voice,
                    options=texts,
                    images=images,
                    option_motifs=opts,
                    answer=next(l for l, o in opts.items() if o == m),
                    foil_letter=next(l for l, o in opts.items() if o == foil),
                )
            )
    return pairs, queries


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    ASSETS.mkdir(exist_ok=True)
    test_forms()
    lib = read(ROOT / "data/library_en.json")
    stories, scenes, thm = defaultdict(list), defaultdict(list), {}
    for item in read(ROOT / "eval/items_v2.json")["items"]:
        m = item["answer"]
        if item["task"] == "scene2motif":
            scenes[m].append(item["image"])
        elif item["task"] == "story2motif":
            stories[m].append(item["text"])
        elif item["task"] == "theorem2motif":
            thm[m] = item["text"]
    pairs, queries = loop(stories, thm, scenes)
    data = dict(
        exact_functor_isomorphism=exact(),
        cross_voice_square=squares(lib, scenes),
        imagination=imagination(),
        loop_pairs=pairs,
        loop_queries=queries,
        probes=PROBES,
    )
    for (key, rows), n in zip(data.items(), [80, 48, 48, 12, 48, 12], strict=True):
        if key != "probes":
            assert len(rows) == len({r["id"] for r in rows}) == n
            print(key, n)
    atomic(HERE / "functor_iso_items.json", data)
    print("All transport, form and boundary tests passed.")


if __name__ == "__main__":
    main()
