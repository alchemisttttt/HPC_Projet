"""Web UI for the search engine (standard library only, no extra dependency).

    uv run python app/server.py
        http://localhost:8000          user search engine (compressed + W-TinyLFU)
        http://localhost:8000/admin    admin comparison page

Only the compressed index is loaded. Posting lists are read from disk with
direct I/O (no OS file cache), then decoded.
Admin page: choose the BM25 scoring (C++ + OpenMP on all cores, or NumPy V1
without hardware optimisation) and the cache case (C0 no cache, C1 LRU,
C2 Segmented LRU, C3 W-TinyLFU). Each (scoring, case) pair has its own cache.
User page: C++ + OpenMP if native/score.dll is built, else NumPy.
    uv run python app/server.py --scorer numpy  to use NumPy on the user page
The search logic is in service.py.
"""
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from service import CASES, SearchService  # noqa: E402

PORT = 8000
STATIC = Path(__file__).parent / "static"

service = None         # SearchService, created in main()
INFO = {}


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, status=200, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send((STATIC / "user.html").read_bytes(), ctype="text/html; charset=utf-8")
        elif path in ("/admin", "/admin/"):
            self._send((STATIC / "admin.html").read_bytes(), ctype="text/html; charset=utf-8")
        elif path == "/api/info":
            self._send({**INFO,
                        "scorers": {k: name for k, (name, _) in service.scorers.items()},
                        "default_scorer": service.default_scorer})
        elif path == "/api/stats":
            self._send(service.stats_rows())
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send({"error": "JSON invalide"}, 400)
            return
        if self.path == "/api/query":                       # user interface
            query = str(body.get("query", "")).strip()[:300]
            if not query:
                self._send({"error": "requête vide"}, 400)
                return
            try:
                page = int(body.get("page", 1))
            except (TypeError, ValueError):
                page = 1
            self._send(service.user_search(query, page))
        elif self.path == "/api/search":                    # admin interface
            query = str(body.get("query", "")).strip()
            scorer = body.get("scorer", service.default_scorer)
            case = body.get("case", "C0")
            if not query or scorer not in service.scorers or case not in CASES:
                self._send({"error": "requête invalide"}, 400)
                return
            self._send(service.admin_search(query, scorer, case))
        elif self.path == "/api/reset":
            service.reset()
            self._send({"ok": True})
        else:
            self._send({"error": "not found"}, 404)

    def log_message(self, *args):          # keep the console quiet
        pass


def dir_mb(path, names):
    return round(sum((Path(path) / n).stat().st_size for n in names) / 1e6, 1)


def main():
    global service
    import argparse

    from datasets import load_from_disk

    from search_engine.compression import load_compressed_index
    from search_engine.config import ROOT, load_config

    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", choices=["auto", "openmp", "numpy"], default="auto",
                    help="BM25 scoring of the user page: openmp = C++/OpenMP, "
                         "numpy = V1 (default: auto)")
    args = ap.parse_args()

    cfg = load_config()
    ds_cfg = cfg["datasets"]["en"]
    capacity_mb = cfg.get("cache", {}).get("capacity_mb", 128)

    print("Chargement de l'index compressé...")
    index = load_compressed_index(ROOT / ds_cfg["compressed_index_dir"], direct=True)
    passages = load_from_disk(str(ROOT / ds_cfg["passages_dir"]))

    service = SearchService(index, passages, capacity_mb,
                            k1=cfg["bm25"]["k1"], b=cfg["bm25"]["b"], scorer=args.scorer)
    INFO.update({
        "n_docs": int(index.n_docs),
        "n_terms": len(index.lexicon),
        "capacity_mb": capacity_mb,
        "compressed_mb": dir_mb(ROOT / ds_cfg["compressed_index_dir"],
                                ["doc_bytes.bin", "tf_bytes.bin",
                                 "doc_offsets.npy", "tf_offsets.npy"]),
        "cases": CASES,
    })

    from search_engine.direct_io import DirectFile
    bypass = DirectFile(ROOT / ds_cfg["compressed_index_dir"] / "meta.json").bypass
    print(f"Prêt : {INFO['n_docs']} passages. Lecture directe sans cache système : "
          f"{'oui' if bypass else 'NON (système non supporté)'}")
    print(f"Calcul BM25 (page utilisateur) : {service.scorer_name}")
    print(f"  Utilisateur : http://localhost:{PORT}")
    print(f"  Admin       : http://localhost:{PORT}/admin")
    HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
