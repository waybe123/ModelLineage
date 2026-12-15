import argparse
import hashlib
import json
import os
import platform
import sqlite3
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import psutil
import torch as t
from PIL import Image, ImageDraw
from sklearn.datasets import load_digits
from sklearn.tree import DecisionTreeClassifier

t.set_num_threads(3)


def save(img, name="view.png"):
    Image.fromarray((np.clip(img, 0, 1) * 255).astype("uint8")).save(name)


def timing(fn):
    with t.no_grad():
        fn()
        if t.cuda.is_available():
            t.cuda.synchronize()
        start = time.perf_counter()
        for i in range(10):
            fn()
        if t.cuda.is_available():
            t.cuda.synchronize()
        return round((time.perf_counter() - start) * 100, 4)


def devices():
    return ["cpu"] + (["cuda"] if t.cuda.is_available() else [])


history = []


def record(value):
    history.append(float(value))


def run(**params) -> dict:
    history.clear()
    t.manual_seed(44)
    np.random.seed(44)
    if t.cuda.is_available():
        t.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    data = experiment(**params)
    mem = psutil.Process().memory_info()
    data.update(
        seconds=round(time.perf_counter() - start, 3),
        peak_RAM_MiB=round(getattr(mem, "peak_wset", mem.rss) / 2**20, 2),
        GPU=t.cuda.get_device_name() if t.cuda.is_available() else "CPU",
        peak_allocated_MiB=round(t.cuda.max_memory_allocated() / 2**20, 2),
        curve=history.copy(),
    )
    Path("report.json").write_text(json.dumps(data, indent=2, default=float))
    return data


busy = threading.Lock()
error = ""


def launch(port: int = 8765):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, mime="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            p = self.path.split("?")[0]
            if p == "/":
                self.reply(
                    Path(__file__).with_name("index.html").read_bytes(),
                    "text/html; charset=utf-8",
                )
            elif p == "/state":
                self.reply(
                    json.dumps(
                        dict(
                            busy=busy.locked(),
                            error=error,
                            curve=history,
                            config=defaults,
                        )
                    ).encode()
                )
            elif p[1:] in ["report.json", "view.png"] and Path(p[1:]).is_file():
                self.reply(
                    Path(p[1:]).read_bytes(),
                    "image/png" if p.endswith("png") else "application/json",
                )
            else:
                self.send_error(404)

        def do_POST(self):
            if (
                self.headers.get("Origin") != f"http://127.0.0.1:{port}"
                or self.path != "/run"
                or not busy.acquire(False)
            ):
                return self.send_error(403)

            def job(raw):
                global error
                try:
                    error = ""
                    params = json.loads(raw)
                    assert set(params) == set(defaults)
                    run(**params)
                except Exception as e:
                    error = str(e)
                finally:
                    busy.release()

            threading.Thread(
                target=job,
                args=(self.rfile.read(min(2048, int(self.headers["Content-Length"]))),),
                daemon=True,
            ).start()
            self.reply(b"{}")

    print(f"http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["gui", "benchmark", *actions])
    parser.add_argument("--config", default="{}", help="JSON keyword arguments")
    a = parser.parse_args()
    print(dict(gui=launch, benchmark=run, **actions)[a.command](**json.loads(a.config)))


def inspect():
    return json.loads(Path("report.json").read_text())


defaults = dict(depth=8, seed=42)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1048576):
            h.update(block)
    return h.hexdigest()


class Store:
    def __init__(self, root="store"):
        self.root = Path(root).resolve()
        self.blobs = self.root / "blobs"
        self.blobs.mkdir(parents=True, exist_ok=True)
        with self.db() as db:
            db.execute(
                "create table if not exists nodes(id text primary key,kind text,parents text,files text,meta text,created text default current_timestamp)"
            )

    @contextmanager
    def db(self):
        with closing(sqlite3.connect(self.root / "index.db", timeout=20)) as db, db:
            yield db

    def put(self, path):
        with (
            tempfile.NamedTemporaryFile(dir=self.root, delete=False) as f,
            open(path, "rb") as src,
        ):
            while block := src.read(1048576):
                f.write(block)
        tmp = Path(f.name)
        key = digest(tmp)
        dest = self.blobs / key
        if dest.exists():
            tmp.unlink()
            if digest(dest) != key:
                raise ValueError("Integrity failure")
        else:
            os.replace(tmp, dest)
        return key

    def get(self, key):
        with self.db() as db:
            r = db.execute(
                "select kind,parents,files,meta from nodes where id=?", (key,)
            ).fetchone()
        if not r:
            raise KeyError(key)
        return dict(
            kind=r[0],
            parents=json.loads(r[1]),
            files=json.loads(r[2]),
            meta=json.loads(r[3]),
        )

    def add(self, kind, parents=(), files=None, meta=None):
        for p in parents:
            self.get(p)
        key = uuid.uuid4().hex
        with self.db() as db:
            db.execute(
                "insert into nodes(id,kind,parents,files,meta) values(?,?,?,?,?)",
                (
                    key,
                    kind,
                    json.dumps(parents),
                    json.dumps(files or {}),
                    json.dumps(meta or {}),
                ),
            )
        return key

    def snapshot(self, path, parent=None):
        base = Path(path).resolve()
        if not base.is_dir() or self.root.is_relative_to(base):
            raise ValueError("Use a separate dataset directory")
        return self.add(
            "dataset",
            [parent] if parent else [],
            {
                p.relative_to(base).as_posix(): self.put(p)
                for p in base.rglob("*")
                if p.is_file()
                and not p.is_symlink()
                and p.resolve().is_relative_to(base)
            },
        )

    def lineage(self, key):
        graph = {}

        def visit(k):
            if k in graph:
                return
            graph[k] = self.get(k)
            for p in graph[k]["parents"]:
                visit(p)

        visit(key)
        return graph

    def refs(self):
        with self.db() as db:
            return [
                v
                for r in db.execute("select files from nodes")
                for v in json.loads(r[0]).values()
            ]

    def verify(self):
        return [
            k
            for k in set(self.refs())
            if not (self.blobs / k).exists() or digest(self.blobs / k) != k
        ]

    def preview(self):
        return sorted({p.name for p in self.blobs.iterdir()} - set(self.refs()))

    def compare(self, a, b):
        x, y = [self.get(k)["files"] for k in (a, b)]
        return {
            k: [x.get(k), y.get(k)] for k in x.keys() | y.keys() if x.get(k) != y.get(k)
        }

    def register(self, path, run):
        return self.add(
            "model", [run], {Path(path).name: self.put(path)}, dict(stage="candidate")
        )


def allocated(p):
    if os.name == "nt":
        import ctypes

        return ctypes.windll.kernel32.GetCompressedFileSizeW(str(p), None)
    return p.stat().st_blocks * 512


def fit(store, key, depth, seed):
    ref = store.get(key)["files"]["digits.npy"]
    path = store.blobs / ref
    if digest(path) != ref:
        raise ValueError("Corrupt dataset")
    data = np.load(path, allow_pickle=False)
    x, y = data[:, :-1], data[:, -1]
    model = DecisionTreeClassifier(max_depth=depth, random_state=seed).fit(
        x[:1400], y[:1400]
    )
    return model, float(model.score(x[1400:], y[1400:]))


def reproduce(run):
    s = Store()
    node = s.get(run)
    m = node["meta"]
    score = fit(s, node["parents"][0], m["depth"], m["seed"])[1]
    return abs(score - m["accuracy"])


def experiment(depth=8, seed=42):
    assert 1 <= depth <= 32
    s = Store()
    rows = []
    image = Image.new("RGB", (880, 240), "#10221e")
    draw = ImageDraw.Draw(image)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        x, y = load_digits(return_X_y=True)
        data = np.column_stack([x, y])
        file = base / "digits.npy"
        np.save(file, data[:-100])
        first = s.snapshot(base)
        np.save(file, data)
        start = time.perf_counter()
        digest(file)
        throughput = file.stat().st_size / 1e6 / (time.perf_counter() - start)
        start = time.perf_counter()
        key = s.snapshot(base, first)
        snapshot = time.perf_counter() - start
        assert s.compare(first, key)
        for i, d in enumerate([3, depth, depth]):
            model, acc = fit(s, key, d, seed)
            record(acc)
            meta = dict(
                depth=d,
                seed=seed,
                accuracy=acc,
                python=platform.python_version(),
                numpy=np.__version__,
                status="complete",
            )
            run = s.add("run", [key], meta=meta)
            tree = model.tree_
            path = base / "tree.npz"
            np.savez(
                path,
                left=tree.children_left,
                right=tree.children_right,
                threshold=tree.threshold,
                feature=tree.feature,
                value=tree.value,
                classes=model.classes_,
            )
            start = time.perf_counter()
            artifact = s.register(path, run)
            elapsed = time.perf_counter() - start
            result = s.add("evaluation", [artifact], meta=dict(accuracy=acc))
            rows.append(
                dict(
                    run=run[:8],
                    depth=d,
                    accuracy=acc,
                    register_ms=elapsed * 1000,
                    hash=s.get(artifact)["files"]["tree.npz"][:10],
                )
            )
            for j, label in enumerate(
                ["Digits v2", "Depth " + str(d), artifact[:8], f"{acc:.2%}"]
            ):
                a, b = 10 + j * 224, 10 + i * 78
                if j:
                    draw.line((a - 46, b + 30, a, b + 30), "#dbbd84", 3)
                draw.rounded_rectangle(
                    (a, b, a + 178, b + 60),
                    10,
                    "#23463c" if j < 3 else "#605030",
                    outline="#94b9a5",
                )
                draw.text((a + 16, b + 16), label, fill="ivory", font_size=22)
    image.save("view.png")
    deviation = reproduce(run)
    assert deviation < 1e-9 and rows[-1]["hash"] == rows[-2]["hash"] and not s.verify()
    graph = s.lineage(result)
    Path("graph.json").write_text(json.dumps(graph, indent=2))
    refs = s.refs()
    logical = sum((s.blobs / k).stat().st_size for k in refs)
    unique = sum((s.blobs / k).stat().st_size for k in set(refs))
    return dict(
        rows=rows,
        run=run,
        hash_MB_s=throughput,
        snapshot_ms=snapshot * 1000,
        query_ms=timing(lambda: s.get(run)),
        graph_ms=timing(lambda: s.lineage(result)),
        logical=logical,
        allocated=sum(allocated(p) for p in s.blobs.iterdir()),
        dedup_ratio=logical / unique,
        deviation=deviation,
    )


def check():
    with tempfile.TemporaryDirectory() as tmp:
        s = Store(Path(tmp) / "db")
        f = Path(tmp) / "x"
        f.write_bytes(b"test")
        k = s.put(f)
        assert s.put(f) == k
        with ThreadPoolExecutor(4) as pool:
            assert (
                len(set(pool.map(lambda i: s.add("test", files={"x": k}), range(12))))
                == 12
            )
        assert not s.preview()
        (s.root / "partial").write_bytes(b"unfinished")
        assert not Store(s.root).verify()
        (s.blobs / k).write_bytes(b"broken")
        assert s.verify() == [k]


def storage():
    return len(Store().refs())


def init():
    return Store()


def method(name):
    return lambda **kwargs: getattr(Store(), name)(**kwargs)


actions = dict(
    init=init,
    snapshot=method("snapshot"),
    register=method("register"),
    log=method("add"),
    compare=method("compare"),
    lineage=method("lineage"),
    verify=method("verify"),
    reproduce=reproduce,
    storage=storage,
    gc=method("preview"),
)
