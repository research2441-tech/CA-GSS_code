"""One shared lexical URL extractor, applied identically to the 2021 and 2023 corpora.

Two views are produced:
  full  - features of the whole URL string (host, path, query)
  host  - features of the host name only; insensitive to whether a page or a
          bare home page was collected, which differs between the two corpora.
"""
import math
import re
from collections import Counter
from urllib.parse import urlsplit
import numpy as np

SUSP_WORDS = ["login", "signin", "verify", "account", "update", "secure", "bank", "confirm", "password",
              "webscr", "ebayisapi", "wallet", "support", "billing", "unlock", "auth"]
SHORTENERS = {"bit.ly", "goo.gl", "tinyurl.com", "t.co", "ow.ly", "is.gd", "buff.ly", "rebrand.ly", "cutt.ly", "shorturl.at"}


def _entropy(s):
    if not s:
        return 0.0
    c = Counter(s); n = len(s)
    return -sum(v / n * math.log2(v / n) for v in c.values())


def _host_feats(host):
    labels = [x for x in host.split(".") if x]
    sld = labels[-2] if len(labels) >= 2 else (labels[0] if labels else "")
    return {
        "h_len": len(host), "h_dots": host.count("."), "h_hyphens": host.count("-"),
        "h_digits": sum(ch.isdigit() for ch in host), "h_digit_ratio": sum(ch.isdigit() for ch in host) / max(len(host), 1),
        "h_labels": len(labels), "h_max_label": max((len(x) for x in labels), default=0),
        "h_is_ip": int(bool(re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host))), "h_www": int(host.startswith("www.")),
        "h_entropy": _entropy(host), "h_punycode": int("xn--" in host), "h_tld_len": len(labels[-1]) if labels else 0,
        "h_sld_len": len(sld), "h_shortener": int(host in SHORTENERS),
        "h_susp_words": sum(w in host for w in SUSP_WORDS), "h_vowel_ratio": sum(ch in "aeiou" for ch in host) / max(len(host), 1),
    }


def extract(url, view="full"):
    u = url.strip()
    if "://" not in u:
        u = "http://" + u
    try:
        sp = urlsplit(u)
        host = (sp.hostname or "").lower()
        path, query = sp.path or "", sp.query or ""
        scheme = sp.scheme.lower()
    except ValueError:
        host, path, query, scheme = "", "", "", "http"
    f = _host_feats(host)
    if view == "host":
        return f
    rest = path + ("?" + query if query else "")
    f.update({
        "u_len": len(url), "u_https": int(scheme == "https"), "u_at": url.count("@"), "u_dslash": int("//" in u.split("://", 1)[-1]),
        "p_len": len(path), "p_depth": path.count("/"), "q_len": len(query), "q_params": query.count("&") + (1 if query else 0),
        "p_digits": sum(ch.isdigit() for ch in rest), "p_special": sum(ch in "-_~%=;!$" for ch in rest),
        "p_susp_words": sum(w in rest.lower() for w in SUSP_WORDS), "p_ext_php_html": int(bool(re.search(r"\.(php|html?|asp)$", path.lower()))),
        "p_entropy": _entropy(rest), "p_has_path": int(len(path.strip("/")) > 0), "u_has_port": int(bool(re.search(r":\d+", host + (":" + str(urlsplit(u).port) if _safe_port(u) else "")))),
    })
    return f


def _safe_port(u):
    try:
        return urlsplit(u).port is not None
    except ValueError:
        return False


def matrix(urls, view="full"):
    rows = [extract(x, view) for x in urls]
    names = list(rows[0])
    return np.array([[r[k] for k in names] for r in rows], dtype=np.float32), names
