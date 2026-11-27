"""python3 -m datanl.app   (PORT and HOST from the environment, as Render sets them)

A chat page for every dataset in data/ that has a words file: type a question, get the answer, the chart,
the table and the code that ran. Standard library server. A dataset is loaded the first time it is asked about."""
import base64
import glob
import io
import re
import urllib.request
import html
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .agent import Agent
from .catalog import questions
from .schema import Schema

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
UPLOADS = os.environ.get("DATANL_UPLOADS", "/tmp/datanl_uploads")
MAX_BYTES = 15 * 1024 * 1024
MAX_UPLOADS = 6  # older uploads are dropped from memory on a small server
ORDER = ["cholesterol_mortality", "flights", "ai_salary_majors", "ikea_seating"]  # the first is the default


def cell(v):
    if isinstance(v, float):
        return "" if v != v else ("%.2f" % v if abs(v) < 1000 else f"{v:,.0f}")
    if isinstance(v, int) and abs(v) >= 1000:
        return f"{v:,}"
    return str(v)


def table(df, rows=15):
    if df is None:
        return ""
    d = df.head(rows)
    head = "".join("<th>%s</th>" % html.escape(str(c)) for c in d.columns)
    body = "".join("<tr>%s</tr>" % "".join("<td>%s</td>" % html.escape(cell(v)) for v in r) for r in d.itertuples(index=False))
    more = "<div class=more>%d of %d rows</div>" % (len(d), len(df)) if len(df) > rows else ""
    return "<table><thead><tr>%s</tr></thead><tbody>%s</tbody></table>%s" % (head, body, more)


def first_line(path):
    for line in open(path, encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            return line.strip()
    return ""


class App:
    def __init__(self):
        names = [os.path.basename(p)[:-4] for p in glob.glob(os.path.join(DATA, "*.csv"))]  # a words file is optional
        self.names = sorted(names, key=lambda n: (ORDER.index(n) if n in ORDER else 99, n))
        self.about = {n: first_line(os.path.join(DATA, n + ".words.md")) if os.path.exists(os.path.join(DATA, n + ".words.md"))
                      else "%s, no words file: columns are found by their own names" % n for n in self.names}
        self.schemas, self.sessions = {}, {}
        self.paths = {n: os.path.join(DATA, n + ".csv") for n in self.names}
        self.uploads = []
        os.makedirs(UPLOADS, exist_ok=True)
        self.lock = threading.Lock()
        self.out = os.path.join(HERE, "out", "app")

    def schema(self, name):
        if name not in self.schemas:
            w = os.path.join(DATA, name + ".words.md")
            self.schemas[name] = Schema(self.paths[name], w if os.path.exists(w) else None)
        return self.schemas[name]

    def add(self, raw, name):
        """a CSV from an upload or a link: checked, saved, and given an automatic words file"""
        import pandas as pd
        if len(raw) > MAX_BYTES:
            raise ValueError("over 15 MB; the free server holds smaller files")
        try:
            df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python", nrows=5)
        except Exception as e:
            raise ValueError("not a readable CSV (%s)" % type(e).__name__)
        if df.shape[1] < 2 or len(df) < 1 or not all(re.search(r"[A-Za-z0-9]", str(c)) for c in df.columns) or len(str(df.columns[0])) == 1:
            raise ValueError("a CSV with a header row, at least two columns and some rows, please")
        slug = re.sub(r"[^a-z0-9]+", "_", os.path.splitext(os.path.basename(name))[0].lower()).strip("_")[:40] or "upload"
        while slug in self.names and slug not in self.uploads:
            slug += "_2"
        path = os.path.join(UPLOADS, slug + ".csv")
        open(path, "wb").write(raw)
        with self.lock:
            self.paths[slug] = path
            self.schemas.pop(slug, None)
            if slug not in self.names:
                self.names.append(slug)
                self.uploads.append(slug)
            self.about[slug] = "uploaded: %s" % name
            while len(self.uploads) > MAX_UPLOADS:
                old = self.uploads.pop(0)
                self.names.remove(old)
                self.schemas.pop(old, None)
            s = self.schema(slug)
        return slug

    def fetch(self, url):
        if not re.match(r"https://[^\s/]+\.[^\s/]+/", url):
            raise ValueError("an https link to a CSV file, please")
        if "github.com/" in url and "/blob/" in url:  # a GitHub page link: its raw file
            url = url.replace("github.com/", "raw.githubusercontent.com/").replace("/blob/", "/")
        req = urllib.request.Request(url, headers={"User-Agent": "DataNL/1.0"})
        with urllib.request.urlopen(req, timeout=25) as r:
            raw = r.read(MAX_BYTES + 1)
        return self.add(raw, url.rsplit("/", 1)[-1].split("?")[0] or "linked.csv")

    def info(self, name):
        s = self.schema(name)
        uses = questions(s)
        examples = s.examples or [q for g, q, e in uses if q in ("eda", "missing values", "correlation matrix")] + \
            [q for g, q, e in uses if g in ("number", "label", "number by label", "two numbers")][::4][:8]
        return {"name": name, "file": s.name, "about": s.about.strip() or "%s rows of %s" % (f"{len(s.df):,}", s.name),
                "words": s.words_text, "auto": s.words_auto,
                "rows": len(s.df), "cols": s.df.shape[1], "examples": examples,
                "uses": [[g, q] for g, q, e in uses], "columns": [[c, s.label(c), s.roles[c]] for c in s.df.columns if s.roles[c] != "ignore"]}

    def ask(self, name, text, session):
        with self.lock:  # one question at a time: matplotlib is not thread-safe, and the box is small
            s = self.schema(name)
            key = (session, name)
            if key not in self.sessions:
                if len(self.sessions) > 500:
                    self.sessions.clear()
                self.sessions[key] = Agent(s, outdir=self.out)
            a = self.sessions[key]
            t0 = time.time()
            try:
                r = a.respond(text)
            except Exception as e:  # a recipe that fails says so; it never guesses
                a.pending = None
                return {"outcome": "abstain", "say": "That broke inside a recipe (%s). Try asking it another way." % type(e).__name__}
            ms = int(1000 * (time.time() - t0))
        out = {k: r.get(k) for k in ("outcome", "say", "read", "chips", "title")}
        out["typos"] = r.get("typos") or []
        out["ms"] = ms
        if r.get("chart") and os.path.exists(r["chart"]):
            out["chart"] = "data:image/png;base64," + base64.b64encode(open(r["chart"], "rb").read()).decode()
            os.remove(r["chart"])
        if r["outcome"] == "act":
            out["table"] = table(r.get("table")) + (table(r["table2"], 10) if r.get("table2") is not None else "")
            out["code"] = r.get("code")
            out["method"] = [[str(k), str(v)] for k, v in r.get("method", [])]
        return out


def handler(app):
    page = open(os.path.join(HERE, "chat.html"), encoding="utf-8").read()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, kind):
            b = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_HEAD(self):
            self.send(200, "", "text/plain")

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self.send(200, page, "text/html; charset=utf-8")
            if path == "/api/datasets":
                return self.send(200, json.dumps([{"name": n, "about": app.about[n]} for n in app.names]), "application/json")
            if path.startswith("/api/dataset/"):
                n = path.rsplit("/", 1)[1]
                if n in app.names:
                    return self.send(200, json.dumps(app.info(n)), "application/json")
            if path == "/favicon.ico":
                return self.send(204, "", "image/x-icon")
            if path == "/healthz":
                return self.send(200, "ok", "text/plain")
            self.send(404, "not found", "text/plain")

        def do_POST(self):
            if self.path.startswith("/api/upload"):
                n = int(self.headers.get("Content-Length", 0))
                if n > MAX_BYTES:
                    return self.send(413, json.dumps({"error": "over 15 MB"}), "application/json")
                name = (self.path.split("name=", 1)[1] if "name=" in self.path else "upload.csv")
                name = urllib.request.unquote(name)[:80]
                try:
                    slug = app.add(self.rfile.read(n), name)
                except Exception as e:
                    return self.send(400, json.dumps({"error": str(e)}), "application/json")
                return self.send(200, json.dumps({"name": slug}), "application/json")
            if self.path == "/api/fetch":
                try:
                    body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 4000)) or b"{}")
                    slug = app.fetch(str(body.get("url", "")).strip())
                except Exception as e:
                    return self.send(400, json.dumps({"error": str(e)}), "application/json")
                return self.send(200, json.dumps({"name": slug}), "application/json")
            if self.path != "/api/ask":
                return self.send(404, "not found", "text/plain")
            try:
                body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 4000)) or b"{}")
            except ValueError:
                return self.send(400, json.dumps({"error": "bad json"}), "application/json")
            text = str(body.get("text") or "").strip()[:300]
            name = body.get("dataset") or app.names[0]
            if not text or name not in app.names:
                return self.send(400, json.dumps({"error": "empty question or unknown dataset"}), "application/json")
            self.send(200, json.dumps(app.ask(name, text, str(body.get("session", "default"))[:64])), "application/json")
    return H


def main():
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8820"))
    app = App()
    print("DataNL on http://%s:%d  datasets: %s" % (host, port, ", ".join(app.names)), flush=True)
    ThreadingHTTPServer((host, port), handler(app)).serve_forever()


if __name__ == "__main__":
    main()
