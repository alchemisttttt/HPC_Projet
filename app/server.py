"""Web UI for the search engine (standard library only, no extra dependency).

    uv run python app/server.py
        http://localhost:8000          user search engine (compressed + W-TinyLFU)
        http://localhost:8000/admin    admin comparison page

Admin page: choose the index (original or compressed) and the cache case
(C0 no cache, C1 LRU, C2 Segmented LRU, C3 W-TinyLFU). Each (index, case)
pair has its own cache. On a miss, the list is read from disk (and decoded
for the compressed index). Disk read mode, switchable on the admin page:
    direct : direct I/O, bypasses the OS file cache (default)
    mmap   : memory map, goes through the OS file cache
    uv run python app/server.py --io mmap      to start in mmap mode
BM25 scoring: C++ + OpenMP on all cores if native/score.dll is built, else NumPy.
    uv run python app/server.py --scorer numpy  to force NumPy (V1), for comparison
The search logic is in service.py.
"""
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from service import CASES, IO_NAMES, SearchService  # noqa: E402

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
            self._send({**INFO, "io": service.io_mode,
                        "io_modes": {m: IO_NAMES.get(m, m) for m in service.io_modes}})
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
            index_kind = body.get("index", "compressed")
            case = body.get("case", "C0")
            if not query or index_kind not in ("original", "compressed") or case not in CASES:
                self._send({"error": "requête invalide"}, 400)
                return
            self._send(service.admin_search(query, index_kind, case))
        elif self.path == "/api/reset":
            service.reset()
            self._send({"ok": True})
        elif self.path == "/api/io":                        # admin: change read mode
            mode = body.get("mode")
            if mode not in service.io_modes:
                self._send({"error": "mode inconnu"}, 400)
                return
            service.set_io(mode)
            self._send({"ok": True, "io": mode})
        else:
            self._send({"error": "not found"}, 404)

    def log_message(self, *args):          # keep the console quiet
        pass


def dir_mb(path, names):
    return round(sum((Path(path) / n).stat().st_size for n in names) / 1e6, 1)


def load_indexes(orig_dir, comp_dir):
    """Both indexes in both read modes. The lexicon and the small arrays are
    loaded once and shared; only the posting data differs between modes:
      direct : read from disk with direct I/O, bypassing the OS cache
      mmap   : memory-mapped, read through the OS cache"""
    import dataclasses

    import numpy as np

    from search_engine.compression import load_compressed_index
    from search_engine.index_io import load_index

    orig_direct = load_index(orig_dir, direct=True)
    comp_direct = load_compressed_index(comp_dir, direct=True, lexicon=orig_direct.lexicon)
    comp_direct.doc_len, comp_direct.idf = orig_direct.doc_len, orig_direct.idf   # same data

    orig_mmap = dataclasses.replace(
        orig_direct,
        doc_ids=np.load(Path(orig_dir) / "doc_ids.npy", mmap_mode="r"),
        tfs=np.load(Path(orig_dir) / "tfs.npy", mmap_mode="r"))
    comp_mmap = dataclasses.replace(
        comp_direct,
        doc_bytes=np.memmap(Path(comp_dir) / "doc_bytes.bin", dtype=np.uint8, mode="r"),
        tf_bytes=np.memmap(Path(comp_dir) / "tf_bytes.bin", dtype=np.uint8, mode="r"))
    return {"direct": (orig_direct, comp_direct), "mmap": (orig_mmap, comp_mmap)}


def main():
    global service
    import argparse

    from datasets import load_from_disk

    from search_engine.config import ROOT, load_config

    ap = argparse.ArgumentParser()
    ap.add_argument("--io", choices=["direct", "mmap"], default="direct",
                    help="read mode active at start for the admin page (default: direct)")
    ap.add_argument("--scorer", choices=["auto", "native", "numpy"], default="auto",
                    help="BM25 scoring: native = C++/OpenMP, numpy = V1 (default: auto)")
    args = ap.parse_args()

    cfg = load_config()
    ds_cfg = cfg["datasets"]["en"]
    capacity_mb = cfg.get("cache", {}).get("capacity_mb", 128)

    print("Chargement des index...")
    io_modes = load_indexes(ROOT / ds_cfg["index_dir"], ROOT / ds_cfg["compressed_index_dir"])
    if args.io == "mmap":
        io_modes = {"mmap": io_modes["mmap"], "direct": io_modes["direct"]}
    original = io_modes["direct"][0]
    passages = load_from_disk(str(ROOT / ds_cfg["passages_dir"]))

    # the user engine always reads directly from disk (low RAM, our cache only)
    service = SearchService(io_modes, passages, capacity_mb,
                            k1=cfg["bm25"]["k1"], b=cfg["bm25"]["b"], user_io="direct",
                            scorer=args.scorer)
    INFO.update({
        "n_docs": int(original.n_docs),
        "n_terms": len(original.lexicon),
        "capacity_mb": capacity_mb,
        "original_mb": dir_mb(ROOT / ds_cfg["index_dir"],
                              ["doc_ids.npy", "tfs.npy", "offsets.npy"]),
        "compressed_mb": dir_mb(ROOT / ds_cfg["compressed_index_dir"],
                                ["doc_bytes.bin", "tf_bytes.bin",
                                 "doc_offsets.npy", "tf_offsets.npy"]),
        "cases": CASES,
        "scorer": service.scorer_name,
    })

    from search_engine.direct_io import DirectFile
    bypass = DirectFile(ROOT / ds_cfg["compressed_index_dir"] / "meta.json").bypass
    print(f"Prêt : {INFO['n_docs']} passages. Lecture directe sans cache système : "
          f"{'oui' if bypass else 'NON (système non supporté)'}")
    print(f"Calcul BM25 : {service.scorer_name}")
    print(f"  Utilisateur : http://localhost:{PORT}")
    print(f"  Admin       : http://localhost:{PORT}/admin")
    HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
