"""Pulls Crossref metadata for every DOI in refs_lib.DOI and writes IEEE-style entries (refs_verified.json)."""
import json, sys, time, urllib.request
from refs_lib import DOI, MANUAL

MONTH = ["Jan.", "Feb.", "Mar.", "Apr.", "May", "Jun.", "Jul.", "Aug.", "Sep.", "Oct.", "Nov.", "Dec."]


def fetch(doi):
    url = "https://api.crossref.org/works/" + urllib.request.quote(doi)
    req = urllib.request.Request(url, headers={"User-Agent": "ref-check (mailto:research@example.org)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["message"]


def initials(given):
    out = []
    for part in given.replace(".", ". ").split():
        if "-" in part:
            out.append("-".join(p[0] + "." for p in part.split("-") if p))
        elif part[0].isalpha():
            out.append(part[0] + ".")
    return " ".join(out)


def ieee(m):
    au = []
    for a in m.get("author", []):
        if "family" in a:
            au.append((initials(a.get("given", "")) + " " + a["family"]).strip())
        elif "name" in a:
            au.append(a["name"])
    if len(au) > 6:
        auth = au[0] + " et al."
    elif len(au) > 2:
        auth = ", ".join(au[:-1]) + ", and " + au[-1]
    else:
        auth = " and ".join(au)
    title = m["title"][0].strip().rstrip(".")
    cont = (m.get("container-title") or [""])[0]
    typ = m.get("type")
    dp = (m.get("published-print") or m.get("issued") or m.get("published-online"))["date-parts"][0]
    year = dp[0]; mon = MONTH[dp[1] - 1] + " " if len(dp) > 1 else ""
    vol, iss, pg = m.get("volume"), m.get("issue"), m.get("page") or m.get("article-number")
    if typ == "proceedings-article":
        s = f'{auth}, "{title}," in {cont}, {mon}{year}'
        if pg: s += f", pp. {pg.replace("-", "–")}"
    elif typ in ("dataset", "posted-content", "other"):
        s = f'{auth}, "{title}," {m.get("publisher", "")}, {year}'
    else:
        s = f'{auth}, "{title}," {cont}'
        if vol: s += f", vol. {vol}"
        if iss: s += f", no. {iss}"
        if pg:
            s += (f", pp. {pg.replace('-', '–')}" if "-" in str(pg) else f", Art. no. {pg}")
        s += f", {mon}{year}"
    import html
    return html.unescape(s + f", doi: {m['DOI']}.")


def fetch_retry(d, tries=6):
    for i in range(tries):
        try:
            return fetch(d)
        except Exception as e:
            if "429" in str(e) and i < tries - 1:
                time.sleep(3 * (i + 1)); continue
            raise


if __name__ == "__main__":
    import os
    path = sys.argv[1] if len(sys.argv) > 1 else "refs_verified.json"
    out = json.load(open(path)) if os.path.exists(path) else {}
    for k, d in DOI.items():
        if out.get(k, {}).get("status") == "VERIFIED":
            continue
        try:
            m = fetch_retry(d)
            out[k] = {"status": "VERIFIED", "doi": m["DOI"], "title": m["title"][0], "ieee": ieee(m),
                      "year": ((m.get("issued") or {}).get("date-parts") or [[None]])[0][0], "type": m.get("type")}
        except Exception as e:
            out[k] = {"status": "UNVERIFIED", "doi": d, "error": str(e)}
        print(k, out[k]["status"], out[k].get("title", "")[:90], flush=True)
        time.sleep(1.5)
    for k, s in MANUAL.items():
        out[k] = {"status": "MANUAL", "ieee": s}
    out.pop("uci327", None) if out.get("uci327", {}).get("status") == "UNVERIFIED" else None
    for k, s in MANUAL.items():
        out[k] = {"status": "MANUAL", "ieee": s}
    json.dump(out, open(path, "w"), indent=1, ensure_ascii=False)
