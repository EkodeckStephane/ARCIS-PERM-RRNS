"""Equal-image Guo–Ping benchmark on the archived P4 representatives."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from cryptography.exceptions import InvalidTag
from reedsolo import RSCodec, ReedSolomonError
from threadpoolctl import threadpool_limits

from channel_candidate import ATTACKS
from narcis import guo_ping_component as guo
from narcis import perm_rrns_core as core

FROZEN = Path(__file__).resolve().parent / "frozen"
CID_SHA = "6cad87fb870deb6b8dc02dd180cb186e57f0f0e6cc84faf7478e011b2035eb90"
HISTORICAL_KEY = hashlib.sha256(b"ARCIS-public-comparison-AEAD-1").digest()
# The same test plaintexts and historical AEAD bytes are used in both Guo–Ping arms.
# This reuses the identical ciphertext, and does not encrypt different data at that nonce.
ROOT = b"ARCIS offline benchmark only 2026-12-03"
# (transmitted symbols, data symbols) for shortened RS over GF(256).
SPEC = {8: [(205, 24)], 32: [(167, 24), (168, 24)], 64: [(193, 27), (193, 27), (194, 26)]}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def read(name):
    parent = FROZEN.parent.parent.parent / "campaign" if name in ("VOC_SELECTION", "FINAL_EMISSION_PLAN") else FROZEN
    return json.loads((parent / (name + ".json")).read_text())

def require(condition, msg):
    if not condition:
        raise ValueError(msg)

def load_cid(path):
    require(sha(path.read_bytes()) == CID_SHA, "Archive CID différente de P4.")
    with ZipFile(path) as z:
        raw = z.read("arrays.npz")
        require(sha(raw) == json.loads(z.read("CID.json"))["sha256"], "Empreinte des tableaux CID.")
    with np.load(io.BytesIO(raw), allow_pickle=False) as obj:
        features = obj["features"]
        cid = guo.CID(int(obj["L"]), tuple(map(int, obj["representatives"])), obj["centroids"], float(obj["delta"]))
    require(features.shape == (7000, 128) and cid.L == 8 and len(set(cid.representatives)) == 256, "Dimensions du CID.")
    require(np.array_equal(guo.decode_labels(features[list(cid.representatives)], cid), np.arange(256)), "Décodage propre du CID.")
    return features[list(cid.representatives)], cid

def load_descriptors(cache, attack, cid):
    contract_raw = (cache / "CONTRACT.json").read_bytes()
    release = sha((FROZEN / "FREEZE_RECEIPT.json").read_bytes())
    contract = dict(identity=dict(release=release, method="guo_candidate", representatives=list(cid.representatives)),
                    n=256, dim=128, chunk=256)
    require(contract_raw == canonical(contract), "Contrat du cache P4 différent.")
    head, raw = (cache / f"{attack}-000000-000256.bin").read_bytes().split(b"\n", 1)
    raw_sha = sha(raw)
    require(json.loads(head) == dict(cache=sha(contract_raw), condition=attack, start=0, end=256, sha256=raw_sha),
            f"Bloc invalide pour {attack}.")
    inp = io.BytesIO(raw)
    result = np.load(inp, allow_pickle=False)
    require(inp.read(1) == b"" and result.shape == (256, 128) and np.isfinite(result).all(), "Tableau PZM invalide.")
    return result, sha(canonical([raw_sha]))

def payload_for(seq, size):
    return hashlib.shake_256(ROOT + seq.to_bytes(8, "big") + size.to_bytes(2, "big")).digest(size)

def rs_blocks(size):
    return [(n, k, RSCodec(n-k, nsize=n)) for n, k in SPEC[size]]

def encode(ciphertext, blocks):
    start = 0
    result = bytearray()
    for n, k, codec in blocks:
        block = ciphertext[start:start+k]
        require(len(block) == k, "Longueur source RS.")
        coded = codec.encode(block)
        require(len(coded) == n, "Longueur codée RS.")
        result.extend(coded)
        start += k
    require(start == len(ciphertext), "Longueur totale RS.")
    return bytes(result)

def decode(received, blocks):
    start = 0
    result = bytearray()
    for n, k, codec in blocks:
        require(len(received[start:start+n]) == n, "Trame RS incomplète.")
        msg, _, _ = codec.decode(received[start:start+n])
        require(len(msg) == k, "Longueur décodée RS.")
        result.extend(msg)
        start += n
    require(start == len(received), "Longueur totale reçue RS.")
    return bytes(result)

def archived_labels(cid_path=None, cache=None):
    artifact = read("GUO_LABEL_MAPS")
    reps = np.array(artifact["representatives"], dtype=int)
    require(artifact["cid_sha256"] == CID_SHA and reps.shape == (256,)
            and len(set(reps.tolist())) == 256 and np.all((0 <= reps) & (reps < 7000)), "Identité du CID.")
    require(set(artifact["conditions"]) == set(ATTACKS), "Conditions des décisions archivées.")
    if (cid_path is None) != (cache is None):
        raise ValueError("Fournir ensemble l’archive CID et le cache.")
    if cid_path is not None:
        clean, cid = load_cid(Path(cid_path))
        require(np.array_equal(reps, cid.representatives), "Représentants différents.")
        clean = np.ascontiguousarray(clean)
        clean_sha = sha(canonical([str(clean.dtype), list(clean.shape)]) + clean.tobytes())
    for attack in ATTACKS:
        row = artifact["conditions"][attack]
        labels = np.array(row["labels"], dtype=int)
        require(labels.shape == (256,) and np.all((0 <= labels) & (labels < 256)), "Décisions hors alphabet.")
        require(attack != "clean" or np.array_equal(labels, np.arange(256)), "Décisions du canal propre.")
        if cid_path is not None:
            f, digest = (clean, clean_sha) if attack == "clean" else load_descriptors(Path(cache), attack, cid)
            require(digest == row["descriptor_sha"] and np.array_equal(guo.decode_labels(f, cid), labels),
                    f"Audit des descripteurs différent pour {attack}.")
        yield attack, reps, labels, row["descriptor_sha"]


def compare_original(truth, decoded, expected, mode, seq):
    # The frozen CID uses L=8. Thus the mandatory final padding symbol is 0.
    restored = decoded[:-1].astype(np.uint8).tobytes() if decoded[-1] == 0 else None
    authenticated = None
    if restored is not None and mode == "aead":
        try:
            restored = core.unprotect(restored, HISTORICAL_KEY, seq)
            authenticated = True
            require(restored == expected, "Discordance authentifiée dans P4.")
        except InvalidTag:
            restored, authenticated = None, False
    outcome = "decode_rejected" if restored is None else "exact" if restored == expected else "incorrect"
    return dict(mode=mode, outcome=outcome, success=int(outcome == "exact"), authenticated=authenticated,
                segments_correct=int(np.count_nonzero(decoded == truth)), segments_total=len(decoded),
                images=len(decoded), delivered_bits=len(expected)*8*int(outcome == "exact"))


def main(out, cid_path=None, cache=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    frozen_comparison = read("COMPARISON_ROWS")
    workload = sorted({(r["sequence"], r["payload_bytes"]) for r in frozen_comparison})
    arcis = pd.DataFrame(read("ARCIS_ROWS"))
    sizes = np.array([q["bytes"] for q in read("VOC_SELECTION")["selected"]])
    reference = {(r["mode"], r["sequence"], r["payload_bytes"], r["attack"]): r for r in frozen_comparison}
    require(len(workload) == 30 and len(reference) == 840 and len(arcis) == 2100, "Grilles gelées incomplètes.")
    original_ok, fresh = [], []
    with threadpool_limits(limits=1):
        for attack, reps, labels, digest in archived_labels(cid_path, cache):
            for seq, size in workload:
                message = payload_for(seq, size)
                for mode in ("native", "aead"):
                    original_data = message if mode == "native" else core.protect(message, HISTORICAL_KEY, seq)
                    truth = np.array(guo.labels_for(original_data, 8))
                    rr = compare_original(truth, labels[truth], message, mode, seq)
                    rr.update(mode=mode, sequence=seq, payload_bytes=size, attack=attack,
                              cover_bytes=int(sizes[reps[truth]].sum()), descriptor_sha=digest)
                    old = reference[(mode, seq, size, attack)]
                    require(all(rr[k] == v for k, v in old.items()), f"Rejeu P4 différent : {mode}, {seq}, {attack}.")
                    original_ok.append(rr)
                blocks = rs_blocks(size)
                ciphertext = core.protect(message, HISTORICAL_KEY, seq)
                tx = np.frombuffer(encode(ciphertext, blocks), dtype=np.uint8)
                rx = labels[tx].astype(np.uint8)
                try:
                    returned = core.unprotect(decode(rx.tobytes(), blocks), HISTORICAL_KEY, seq)
                    require(returned == message, "Discordance authentifiée.")
                    outcome = "exact"
                except ReedSolomonError:
                    outcome = "rs_rejected"
                except InvalidTag:
                    outcome = "authentication_failed"
                cover_rows = reps[tx]
                fresh.append(dict(sequence=seq, payload_bytes=size, attack=attack, images=len(tx),
                                  cover_bytes=int(sizes[cover_rows].sum()), outcome=outcome,
                                  success=int(outcome == "exact"), symbol_errors=int(np.count_nonzero(tx != rx)),
                                  distinct_images=len(set(cover_rows.tolist())), descriptor_sha=digest,
                                  cover_sequence_sha=sha(canonical(cover_rows.tolist()))))
            print("Condition vérifiée :", attack, flush=True)
    new = pd.DataFrame(fresh)
    keys = ["sequence", "payload_bytes", "attack"]
    require(len(new) == 420 and not new.duplicated(keys).any(), "Grille Guo–Ping RS incomplète.")
    require(int(new.loc[new.attack == "clean", "success"].sum()) == 30, "Échec en canal propre.")
    matched = arcis.merge(new, on=keys, suffixes=("_arcis", "_guo_rs"), validate="many_to_one")
    require(len(matched) == 2100 and (matched.images_arcis == matched.images_guo_rs).all(), "Trafic ou appariement non identique.")
    panel = arcis.groupby(keys, as_index=False).agg(arcis_success_mean=("success", "mean"),
                                                  arcis_cover_bytes_mean=("cover_bytes", "mean"),
                                                  arcis_framing_bytes=("metadata_bytes", "first"))
    panel = panel.merge(new, on=keys, validate="one_to_one")
    panel["paired_arcis_minus_guo"] = panel.arcis_success_mean - panel.success
    summary = panel.groupby(["payload_bytes", "attack"], sort=False, as_index=False).agg(
        workloads=("sequence", "size"), image_count=("images", "first"), arcis_recovery=("arcis_success_mean", "mean"),
        guo_rs_recovery=("success", "mean"), recovery_difference=("paired_arcis_minus_guo", "mean"),
        arcis_mean_cover_bytes=("arcis_cover_bytes_mean", "mean"), guo_mean_cover_bytes=("cover_bytes", "mean"))
    pd.DataFrame(original_ok).to_csv(out/"01_guo_p4_replay.csv", index=False)
    new.to_csv(out/"02_guo_rs_trials.csv", index=False)
    panel.to_csv(out/"03_equal_images_panel.csv", index=False)
    summary.to_csv(out/"04_equal_images_by_condition.csv", index=False)
    print(summary.groupby("payload_bytes")[["arcis_recovery", "guo_rs_recovery"]].mean().to_string())
    return {"p4_comparator_rows_verified": len(original_ok), "guo_rs_trials": len(new),
            "arcis_frozen_rows_joined": len(matched), "images_equal_all_trials": True,
            "same_original_cover_octets_all_trials": bool((matched.cover_bytes_arcis == matched.cover_bytes_guo_rs).all()),
            "guo_comparator_framing": "not specified; cover bytes only",
            "config": SPEC}
