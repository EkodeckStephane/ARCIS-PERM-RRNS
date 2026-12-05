"""ARCIS application-byte capture over local sockets and matched controls."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from socket import socketpair
import hashlib
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from equal_images import canonical, read, require, sha
from narcis import session_v1 as session
from narcis.transport_frames import HEADER

PROXIES = ("voc_theme", "voc_uniform")
MODELS = ("images_order", "frame_sizes", "combined")

def read_exact(reader, length):
    data = reader.read(length)
    require(len(data) == length, "Trame tronquée dans la capture.")
    return data

def capture(paths, size, seq, key, executor):
    bodies = tuple(p.read_bytes() for p in paths)
    groups = tuple(bodies[i:i+5] for i in range(0, len(bodies), 5))
    manifest = session.make_manifest(key, seq, size)
    tx_records = session.authenticated_frames(key, manifest, groups)
    header_size = HEADER.size + session.TAG_BYTES

    def receive(receiver):
        with receiver.makefile("rb") as reader:
            raw_manifest = read_exact(reader, len(manifest))
            _, _, count = session.parse_manifest(key, raw_manifest)
            records, heads = [], []
            for _ in range(count):
                head = read_exact(reader, header_size)
                _, _, body_size = HEADER.unpack_from(head)
                require(0 < body_size <= 16*1024*1024, "Taille hors contrat.")
                records.append(head + read_exact(reader, body_size))
                heads.append(head)
            require(reader.read(1) == b"", "Octets excédentaires.")
            require(session.verify_frames(key, raw_manifest, records) == groups, "Capture différente des corps émis.")
            digest = hashlib.sha256(raw_manifest)
            for record in records:
                digest.update(record)
            return raw_manifest, heads, sum(map(len, records)) + len(raw_manifest), digest.hexdigest()

    sender, receiver = socketpair()
    with sender, receiver:
        future = executor.submit(receive, receiver)
        try:
            sender.sendall(manifest)
            for record in tx_records:
                sender.sendall(record)
        finally:
            sender.shutdown(1)
        return future.result()

def visual_feature(path):
    with Image.open(path) as image:
        x = np.asarray(image.convert("RGB").resize((64, 64), Image.Resampling.BICUBIC), dtype=float)/255
    histogram = np.concatenate([np.histogram(x[:, :, i], bins=8, range=(0, 1))[0]/4096 for i in range(3)])
    return np.r_[np.log(path.stat().st_size), x.mean(axis=(0, 1)), x.std(axis=(0, 1)),
                 np.abs(np.diff(x, axis=0)).mean(), np.abs(np.diff(x, axis=1)).mean(), histogram]

def visual_summary(x):
    dist = np.abs(np.diff(x, axis=0))
    boundary = np.arange(1, len(x)) % 5 == 0
    return np.r_[x.mean(0), x.std(0), dist.mean(0), dist.std(0),
                 dist[~boundary].mean(0), dist[boundary].mean(0)]

def frame_summary(manifest, heads, nbytes):
    header_values = [HEADER.unpack_from(h) for h in heads]
    length = np.array([h[2] for h in header_values])
    raw_tags = np.array([list(h[HEADER.size:]) for h in heads], dtype=np.uint8)
    tags = np.unpackbits(raw_tags, axis=1).mean(1)
    return np.r_[len(manifest), len(heads), len(heads[0]), np.log(nbytes), np.log(length).mean(),
                 np.log(length).std(), np.log(np.quantile(length, [.05, .5, .95])),
                 np.abs(np.diff(np.log(length))).mean(), tags.mean(), tags.std()]

def choose_theme(annotations, selection):
    themes = defaultdict(list)
    for i, entry in enumerate(selection):
        p = annotations / (entry["id"] + ".xml")
        labels = {obj.findtext("name") for obj in ET.parse(p).getroot().findall("object")
                  if obj.findtext("name")}
        for label in labels:
            themes[label].append(i)
    return {label: np.asarray(rows) for label, rows in sorted(themes.items()) if len(rows) >= 580}

def pairs_interval(frame, seed=20261205):
    pos = frame[frame.label == 1].sort_values(["bank", "seq"])
    neg = frame[frame.label == 0].sort_values(["bank", "seq"])
    require(list(zip(pos.bank, pos.seq)) == list(zip(neg.bank, neg.seq)), "Paires AUC incomplètes.")
    x, y = pos.score.to_numpy(), neg.score.to_numpy()
    matrix = .5*((x[:, None] >= y).astype(float)+(x[:, None] > y))
    rng = np.random.default_rng(seed)
    banks = [np.flatnonzero(pos.bank.to_numpy() == b) for b in sorted(pos.bank.unique())]
    draw = np.concatenate([rng.choice(ii, size=(10000, len(ii))) for ii in banks], axis=1)
    values = matrix[draw[:, :, None], draw[:, None, :]].mean(axis=(1, 2))
    return np.quantile(values, [.025, .975])

def main(jpeg_dir, annotations_dir, out):
    jpeg_dir, out = map(Path, (jpeg_dir, out))
    require(jpeg_dir.is_dir(), "Dossier VOC JPEGImages requis.")
    out.mkdir(parents=True, exist_ok=True)
    selection = read("VOC_SELECTION")["selected"]
    receipt = read("FREEZE_RECEIPT")
    frozen = Path(__file__).resolve().parents[2]/"campaign"
    require(sha((frozen/"VOC_SELECTION.json").read_bytes()) == receipt["selection_sha"], "Sélection modifiée.")
    require(sha((frozen/"FINAL_EMISSION_PLAN.json").read_bytes()) == receipt["emission_plan_sha"], "Plan modifié.")
    plan = [x for x in read("FINAL_EMISSION_PLAN")["cases"] if x["method"] == "rrns" and x["status"] == "ADMISSIBLE"]
    require(len(plan) == 150 and len(selection) == 7000, "Plan P4 incomplet.")
    paths = [jpeg_dir/(q["id"]+".jpg") for q in selection]
    for path, entry in zip(paths, selection, strict=True):
        with path.open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"], f"Image VOC modifiée : {path.name}")
    recorded_themes = read("VOC_THEMES")
    themes = {label: np.asarray(rows) for label, rows in recorded_themes.items()}
    if annotations_dir is not None:
        from_annotations = choose_theme(Path(annotations_dir), selection)
        require({k:v.tolist() for k,v in from_annotations.items()} == recorded_themes, "Différence avec les annotations VOC.")
    require(bool(themes), "Aucun thème VOC de taille suffisante.")
    print("7 000 images validées. Thèmes admissibles :", {k:len(v) for k,v in themes.items()}, flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        visual = np.asarray(list(pool.map(visual_feature, paths)))

    rows, vectors = [], []
    with ThreadPoolExecutor(max_workers=1) as io_worker:
        for i, case in enumerate(sorted(plan, key=lambda x: (x["payload_bytes"], x["seed"], x["sequence"]))):
            bank, seq, size = (case[k] for k in ("seed", "sequence", "payload_bytes"))
            positive = case["rows"]
            require(sha(canonical(positive)) == case["rows_sha"], "Séquence ARCIS modifiée.")
            rng = np.random.default_rng(int(sha(canonical(["framed-album-v1", bank, seq, size]))[:16], 16))
            theme = sorted(themes)[int(rng.integers(len(themes)))]
            themed = rng.choice(themes[theme], size=len(positive), replace=False)
            ordered = sorted(themed.tolist(), key=lambda ix: selection[ix]["id"])
            controls = {"arcis": positive, "voc_theme": ordered,
                        "voc_uniform": rng.choice(len(paths), size=len(positive), replace=False).tolist()}
            for kind, ids in controls.items():
                key = hashlib.sha256(canonical(["public-framing-fixture-v1", bank, seq, size, kind])).digest()
                manifest, headers, nbytes, capture_sha = capture([paths[j] for j in ids], size, seq, key, io_worker)
                # Cadrage identique dans les bras. La clé reste hors des variables du classifieur.
                flags = dict(bank=bank, seq=seq, payload_bytes=size, kind=kind, label=int(kind == "arcis"),
                             split="train" if seq % 10 < 6 else "test", theme=theme if kind == "voc_theme" else "",
                             images=len(ids), capture_bytes=nbytes, manifest_bytes=len(manifest),
                             header_bytes_per_image=len(headers[0]), capture_sha256=capture_sha,
                             cover_order_sha256=sha(canonical(ids)))
                require(nbytes == len(manifest)+sum(len(h) for h in headers)+sum(selection[j]["bytes"] for j in ids),
                        "Compte d’octets divergents.")
                rows.append(flags)
                a, b = visual_summary(visual[ids]), frame_summary(manifest, headers, nbytes)
                vectors.append({"images_order": a, "frame_sizes": b, "combined": np.r_[a, b]})
            if (i+1) % 25 == 0:
                print(f"{i+1}/150 groupes de captures terminés.", flush=True)
    meta = pd.DataFrame(rows)
    require(len(meta) == 450, "Captures manquantes.")
    rates, scores, roc = [], [], []
    with threadpool_limits(limits=1):
        for proxy in PROXIES:
            for size in (8, 32, 64):
                selector = (meta.payload_bytes == size) & meta.kind.isin(["arcis", proxy])
                train = meta[selector & meta.split.eq("train")]
                test = meta[selector & meta.split.eq("test")]
                require(len(train) == 60 and len(test) == 40 and not set(train.seq)&set(test.seq), "Partition sessions.")
                for model_name in MODELS:
                    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000, random_state=20261205))
                    model.fit(np.stack([vectors[j][model_name] for j in train.index]), train.label)
                    v = model.decision_function(np.stack([vectors[j][model_name] for j in test.index]))
                    result = test.assign(score=v, observer=model_name, control=proxy)
                    low, high = pairs_interval(result)
                    auc = roc_auc_score(test.label, v)
                    rates.append(dict(control=proxy, payload_bytes=size, observer=model_name,
                                      train_rows=len(train), test_rows=len(test), roc_auc=auc, descriptive_p025=low,
                                      descriptive_p975=high))
                    scores.append(result)
                    fpr, tpr, threshold = roc_curve(test.label, v)
                    roc.extend(dict(control=proxy, payload_bytes=size, observer=model_name, fpr=f, tpr=t, threshold=h)
                               for f, t, h in zip(fpr, tpr, threshold, strict=True))
    meta.to_csv(out/"05_frame_capture_manifest.csv", index=False)
    pd.concat(scores, ignore_index=True).to_csv(out/"06_framed_observer_test_scores.csv", index=False)
    pd.DataFrame(rates).to_csv(out/"07_framed_observer_auc.csv", index=False)
    pd.DataFrame(roc).to_csv(out/"08_framed_observer_roc.csv", index=False)
    return {"captures": len(meta), "capture_bytes": int(meta.capture_bytes.sum()), "models": len(rates),
            "split": "workload identifiers, six per size training and four held out, across fixed banks; shared VOC images",
            "control": "VOC semantic-theme ordered proxy; uniform comparator as sensitivity analysis",
            "transport_scope": "local application framing, no operational timing or authentic human traffic",
            "timing_features": False, "hypers": {"logistic_C": 1, "seed": 20261205}}
