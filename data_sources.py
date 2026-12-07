"""Dataset loaders, grouping keys and the indicator acquisition-cost model.

Three corpora are used:
  * UCI Phishing Websites (dataset 327): 11,055 records, 30 ternary indicators.
  * Hannousse & Yahiouche web-page phishing corpus: 11,430 URLs, 87 indicators + raw URL.
  * PhiUSIIL (cleaned release): 235,370 URLs; only the raw URLs are used here
    (cross-dataset, temporally separated test with one shared URL extractor).

The acquisition-cost model maps every indicator to the set of network
sources that must be contacted to compute it.  A source is paid once per
page, however many indicators it feeds (shared queries are counted once).
Latencies are modelling assumptions (median milliseconds per page); their
influence is examined with a log-normal perturbation analysis in analyze.py.
"""
import os
import numpy as np
import pandas as pd

DATA_DIR = os.environ.get("PHISH_DATA_DIR", os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------- sources
# name: (median latency in ms, contacts a third party?, contacts the target site?)
SOURCES = {
    "url":        (0.05, False, False),   # string parsing, local lists
    "dns":        (40.0, False, False),   # resolver lookup
    "tls":        (180.0, False, True),   # TLS handshake + certificate inspection
    "port":       (300.0, False, True),   # probe of non-standard ports
    "page":       (800.0, False, True),   # HTTP GET, redirects, HTML parse
    "whois":      (1200.0, True, False),  # WHOIS / RDAP query
    "traffic":    (300.0, True, False),   # traffic-rank API
    "pagerank":   (300.0, True, False),   # page-rank API
    "search":     (500.0, True, False),   # search-engine index query
    "backlink":   (500.0, True, False),   # backlink count service
    "reputation": (150.0, True, False),   # phishing/reputation list query
}
SOURCE_NAMES = list(SOURCES)

UCI_COLS = ["having_IP_Address", "URL_Length", "Shortining_Service", "having_At_Symbol",
            "double_slash_redirecting", "Prefix_Suffix", "having_Sub_Domain", "SSLfinal_State",
            "Domain_registeration_length", "Favicon", "port", "HTTPS_token", "Request_URL",
            "URL_of_Anchor", "Links_in_tags", "SFH", "Submitting_to_email", "Abnormal_URL",
            "Redirect", "on_mouseover", "RightClick", "popUpWidnow", "Iframe", "age_of_domain",
            "DNSRecord", "web_traffic", "Page_Rank", "Google_Index", "Links_pointing_to_page",
            "Statistical_report"]

UCI_SOURCES = {
    "having_IP_Address": {"url"}, "URL_Length": {"url"}, "Shortining_Service": {"url"},
    "having_At_Symbol": {"url"}, "double_slash_redirecting": {"url"}, "Prefix_Suffix": {"url"},
    "having_Sub_Domain": {"url"}, "HTTPS_token": {"url"},
    "SSLfinal_State": {"tls"}, "port": {"port"},
    "Favicon": {"page"}, "Request_URL": {"page"}, "URL_of_Anchor": {"page"},
    "Links_in_tags": {"page"}, "SFH": {"page"}, "Submitting_to_email": {"page"},
    "Redirect": {"page"}, "on_mouseover": {"page"}, "RightClick": {"page"},
    "popUpWidnow": {"page"}, "Iframe": {"page"},
    "Domain_registeration_length": {"whois"}, "Abnormal_URL": {"whois"},
    "age_of_domain": {"whois"}, "DNSRecord": {"whois"},
    "web_traffic": {"traffic"}, "Page_Rank": {"pagerank"}, "Google_Index": {"search"},
    "Links_pointing_to_page": {"backlink"}, "Statistical_report": {"dns", "reputation"},
}

HANN_CONTENT = ["nb_hyperlinks", "ratio_intHyperlinks", "ratio_extHyperlinks", "ratio_nullHyperlinks",
                "nb_extCSS", "ratio_intRedirection", "ratio_extRedirection", "ratio_intErrors",
                "ratio_extErrors", "login_form", "external_favicon", "links_in_tags", "submit_email",
                "ratio_intMedia", "ratio_extMedia", "sfh", "iframe", "popup_window", "safe_anchor",
                "onmouseover", "right_clic", "empty_title", "domain_in_title", "domain_with_copyright"]
HANN_EXTERNAL = {"whois_registered_domain": {"whois"}, "domain_registration_length": {"whois"},
                 "domain_age": {"whois"}, "web_traffic": {"traffic"}, "dns_record": {"dns"},
                 "google_index": {"search"}, "page_rank": {"pagerank"}}


def _hann_sources(col):
    if col in HANN_EXTERNAL:
        return HANN_EXTERNAL[col]
    if col in HANN_CONTENT or col in ("nb_redirection", "nb_external_redirection"):
        return {"page"}
    if col == "statistical_report":
        return {"dns", "reputation"}
    return {"url"}


class Dataset:
    """Container: X (float32), y (1 = phishing), feature names, groups, source map."""

    def __init__(self, name, X, y, features, groups, feat_sources, urls=None):
        self.name, self.X, self.y = name, X.astype(np.float32), y.astype(int)
        self.features, self.groups, self.urls = list(features), np.asarray(groups), urls
        self.feat_sources = [set(feat_sources[f]) for f in self.features]
        self.d = len(self.features)
        self.S = np.array([[s in fs for s in SOURCE_NAMES] for fs in self.feat_sources], dtype=bool)
        self.lat = np.array([SOURCES[s][0] for s in SOURCE_NAMES])
        self.third = np.array([SOURCES[s][1] for s in SOURCE_NAMES])
        used_any = self.S.any(0)
        self.lat_total = float(self.lat[used_any].sum())

    def sources_of(self, mask):
        m = np.asarray(mask, bool)
        return self.S[m].any(0) if m.any() else np.zeros(len(SOURCE_NAMES), bool)

    def cost(self, mask, lat=None):
        """Normalised serial acquisition cost c(b) in [0,1]."""
        lat = self.lat if lat is None else lat
        return float(lat[self.sources_of(mask)].sum() / lat[self.S.any(0)].sum())

    def acquisition(self, mask, lat=None):
        lat = self.lat if lat is None else lat
        s = self.sources_of(mask)
        return {"serial_ms": float(lat[s].sum()), "parallel_ms": float(lat[s].max() if s.any() else 0.0),
                "n_sources": int(s.sum()), "n_third_party": int((s & self.third).sum()),
                "sources": [n for n, k in zip(SOURCE_NAMES, s) if k]}

    def external_mask(self):
        """Indicators that need at least one third-party query."""
        return np.array([bool(self.S[j] @ self.third) for j in range(self.d)])


def _vector_groups(X):
    keys = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).values
    _, g = np.unique(keys, return_inverse=True)
    return g


def load_uci(dedup=False):
    df = pd.read_csv(os.path.join(DATA_DIR, "uci_phishing_websites.csv"))
    df = df.drop(columns=[c for c in df.columns if c.lower() == "index"])
    df.columns = UCI_COLS + ["Result"]
    if dedup:
        df = df.drop_duplicates().reset_index(drop=True)
    y = (df["Result"].values == -1).astype(int)
    X = df[UCI_COLS].values
    return Dataset("UCI-dedup" if dedup else "UCI", X, y, UCI_COLS, _vector_groups(X), UCI_SOURCES)


def registered_domain(url):
    global _TLD
    if _TLD is None:
        _TLD = _make_tld()
    ext = _TLD(url)
    return (ext.domain + "." + ext.suffix) if ext.suffix else ext.domain


def _make_tld():
    import tldextract
    return tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)


_TLD = None


def load_hannousse():
    global _TLD
    if _TLD is None:
        _TLD = _make_tld()
    parts = [pd.read_parquet(os.path.join(DATA_DIR, f)) for f in ("hannousse_train.parquet", "hannousse_test.parquet")]
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(subset="url").reset_index(drop=True)
    feats = [c for c in df.columns if c not in ("url", "status")]
    y = (df["status"].values == "phishing").astype(int)
    doms = df["url"].map(registered_domain).str.lower().values
    _, g = np.unique(doms, return_inverse=True)
    src = {c: _hann_sources(c) for c in feats}
    return Dataset("Hannousse", df[feats].values.astype(float), y, feats, g, src, urls=df["url"].values)


def load_phiusiil_urls():
    m = pd.read_parquet(os.path.join(DATA_DIR, "phiusiil_metadata.parquet"),
                        columns=["phiusiil_url", "label_int", "phiusiil_domain"])
    y = (m["label_int"].values == 0).astype(int)   # 0 = phishing in this release
    return m["phiusiil_url"].values, y, m["phiusiil_domain"].values
