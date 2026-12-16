"""latex_omml.py -- convert the manuscript's equation strings into native Word math.

The previous build inserted the LaTeX-like source as literal text ("z_{t,k} = E(x_{t,k})
+ phi(k)"), which is not a typeset equation: subscripts stayed as "_" and braces were
visible. This module parses the small LaTeX subset actually used in the paper and emits
Office Math (OMML) so that Word renders real subscripts, superscripts, fractions,
sums, norms and operators.

Supported subset (deliberately small and exhaustive for this manuscript):
  _{} ^{}       sub/superscript
  \\frac{a}{b}   fraction
  \\sum_{}^{}    summation
  \\sqrt{a}
  \\left( \\right) \\| \\|,  \\cdot, \\odot, \\partial, \\nabla, \\sigma, \\lambda,
  \\phi, \\psi, \\alpha, \\beta, \\gamma, \\epsilon, \\times, \\approx, \\leq, \\geq,
  \\int, \\infty, \\mathrm{...}, \\mathcal{...}, \\hat{...}
Anything unrecognised is emitted as literal text so the build never fails silently.
"""
from xml.sax.saxutils import escape

NS = ('xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
      'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"')

GREEK = {
    "alpha": "\u03b1", "beta": "\u03b2", "gamma": "\u03b3", "delta": "\u03b4",
    "epsilon": "\u03b5", "varepsilon": "\u03b5", "zeta": "\u03b6", "eta": "\u03b7",
    "theta": "\u03b8", "kappa": "\u03ba", "lambda": "\u03bb", "mu": "\u03bc",
    "nu": "\u03bd", "xi": "\u03be", "pi": "\u03c0", "rho": "\u03c1",
    "sigma": "\u03c3", "tau": "\u03c4", "phi": "\u03c6", "varphi": "\u03c6",
    "chi": "\u03c7", "psi": "\u03c8", "omega": "\u03c9",
    "Gamma": "\u0393", "Delta": "\u0394", "Theta": "\u0398", "Lambda": "\u039b",
    "Sigma": "\u03a3", "Phi": "\u03a6", "Psi": "\u03a8", "Omega": "\u03a9",
}
SYMBOLS = {
    "cdot": "\u22c5", "odot": "\u2299", "times": "\u00d7", "approx": "\u2248",
    "leq": "\u2264", "le": "\u2264", "geq": "\u2265", "ge": "\u2265",
    "partial": "\u2202", "nabla": "\u2207", "infty": "\u221e", "in": "\u2208",
    "to": "\u2192", "rightarrow": "\u2192", "sim": "\u223c", "propto": "\u221d",
    "%": "%", ",": "\u2009",
}
FUNCS = {"exp", "log", "ln", "sin", "cos", "tan", "max", "min", "argmax", "argmin",
         "softmax", "sigmoid", "tanh", "mean", "det"}
NARY = {"sum": "\u2211", "prod": "\u220f", "int": "\u222b"}


def _run(text, upright=False):
    if not text:
        return ""
    style = '<m:rPr><m:sty m:val="p"/></m:rPr>' if upright else ""
    return f'<m:r>{style}<m:t xml:space="preserve">{escape(text)}</m:t></m:r>'


def _group(s, i):
    """Return (content, next_index) for the group starting at s[i]."""
    if i >= len(s):
        return "", i
    if s[i] == "{":
        depth, j = 0, i
        while j < len(s):
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
                if depth == 0:
                    return s[i + 1:j], j + 1
            j += 1
        return s[i + 1:], len(s)
    # single token
    if s[i] == "\\":
        j = i + 1
        while j < len(s) and s[j].isalpha():
            j += 1
        return s[i:j], j
    return s[i], i + 1


def _parse(s):
    """Parse the subset into an OMML fragment."""
    out = []
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            j = i + 1
            while j < n and s[j].isalpha():
                j += 1
            cmd = s[i + 1:j] if j > i + 1 else s[i:i + 2]
            i = j if j > i + 1 else i + 2
            if cmd == "frac":
                a, i = _group(s, i)
                b, i = _group(s, i)
                out.append(f"<m:f><m:num>{_parse(a)}</m:num>"
                           f"<m:den>{_parse(b)}</m:den></m:f>")
            elif cmd == "sqrt":
                a, i = _group(s, i)
                out.append(f"<m:rad><m:radPr><m:degHide m:val=\"1\"/></m:radPr>"
                           f"<m:deg/><m:e>{_parse(a)}</m:e></m:rad>")
            elif cmd in NARY:
                sub, sup = "", ""
                if i < n and s[i] == "_":
                    sub, i = _group(s, i + 1)
                if i < n and s[i] == "^":
                    sup, i = _group(s, i + 1)
                body, i = _group(s, i)
                chr_ = NARY[cmd]
                hide_sub = '<m:subHide m:val="1"/>' if not sub else ""
                hide_sup = '<m:supHide m:val="1"/>' if not sup else ""
                pr = ('<m:naryPr><m:chr m:val="' + chr_ + '"/>'
                      '<m:limLoc m:val="undOvr"/>' + hide_sub + hide_sup + '</m:naryPr>')
                out.append(f"<m:nary>{pr}<m:sub>{_parse(sub)}</m:sub>"
                           f"<m:sup>{_parse(sup)}</m:sup><m:e>{_parse(body)}</m:e></m:nary>")
            elif cmd in ("mathrm", "text", "mathcal", "operatorname"):
                a, i = _group(s, i)
                out.append(_run(a, upright=(cmd != "mathcal")))
            elif cmd in ("overline", "bar"):
                a, i = _group(s, i)
                out.append('<m:bar><m:barPr><m:pos m:val="top"/></m:barPr>'
                           f'<m:e>{_parse(a)}</m:e></m:bar>')
            elif cmd in ("hat", "tilde", "dot"):
                a, i = _group(s, i)
                chr_map = {"hat": "\u0302", "tilde": "\u0303", "dot": "\u0307"}
                out.append('<m:acc><m:accPr><m:chr m:val="' + chr_map[cmd] + '"/></m:accPr>'
                           f'<m:e>{_parse(a)}</m:e></m:acc>')
            elif cmd in ("ldots", "cdots", "dots"):
                out.append(_run("\u2026"))
            elif cmd in ("quad", "qquad"):
                out.append(_run("\u2003"))
            elif cmd in ("left", "right", "big", "Big"):
                # swallow and emit the delimiter that follows
                if i < n:
                    ch = s[i]
                    if ch == "\\":
                        # \<punct> such as \| or \{ : a single escaped character
                        esc = s[i + 1] if i + 1 < n else ""
                        if esc == "|":
                            out.append(_run("\u2016"))       # norm
                            i += 2
                        elif esc.isalpha():
                            m = i + 1
                            while m < n and s[m].isalpha():
                                m += 1
                            name = s[i + 1:m]
                            out.append(_run({"\lVert": "\u2016",
                                             "rVert": "\u2016",
                                             "vert": "|"}.get(name, "")))
                            i = m
                        else:
                            out.append(_run(esc))
                            i += 2
                    else:
                        out.append(_run("" if ch == "." else ch))
                        i += 1
            elif cmd == "|":
                out.append(_run("\u2016"))
            elif cmd in GREEK:
                out.append(_run(GREEK[cmd]))
            elif cmd in SYMBOLS:
                out.append(_run(SYMBOLS[cmd]))
            elif cmd in FUNCS:
                out.append(_run(cmd, upright=True))
            else:
                out.append(_run(cmd))
        elif c in "_^":
            base = out.pop() if out else _run("")
            arg, i = _group(s, i + 1)
            tag = "sSub" if c == "_" else "sSup"
            inner = "sub" if c == "_" else "sup"
            out.append(f"<m:{tag}><m:e>{base}</m:e>"
                       f"<m:{inner}>{_parse(arg)}</m:{inner}></m:{tag}>")
        elif c == "{":
            grp, i = _group(s, i)
            out.append(_parse(grp))
        elif c == "}":
            i += 1
        elif c.isspace():
            out.append(_run(" "))
            i += 1
        else:
            # accumulate a run of ordinary characters
            j = i
            while j < n and s[j] not in "\\_^{}" and not s[j].isspace():
                j += 1
            chunk = s[i:j]
            if chunk in FUNCS:
                out.append(_run(chunk, upright=True))
            else:
                out.append(_run(chunk))
            i = j
    return "".join(out)


def latex_to_omml(latex_text):
    """Return an <m:oMath> XML string for the given subset of LaTeX."""
    return f"<m:oMath {NS}>{_parse(latex_text)}</m:oMath>"