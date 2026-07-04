"""Strict-causal test-set MRR stratification for TGB link prediction.

Ported from the tempest-embedding project (tempest_walks/stratify.py) and adapted to
this DyGLib/TPNet eval loop. Gated behind ``--stratify`` in evaluate_link_prediction.py.

After a normal eval, this captures, for every test positive, its reciprocal rank
(recomputed with the EXACT TGB MRR formula from the same pos/neg scores the TGB
Evaluator consumes) plus strict-causal metadata (endpoint-seen, pair ever-seen/count,
source degree). It then writes stratum tables + headroom sizing to localize where the
model's MRR is lost.

The metadata uses DEDICATED analysis counters (a per-node degree array + a sparse
per-undirected-pair count dict), seeded over train+val and updated AFTER each test batch
— mirroring the strict-causal order: query BEFORE the batch's edges are counted, update
AFTER scoring. Nothing here touches the model or its gradients.

Public entry point: ``run_stratification(...)``.
"""
import json
import pathlib
from collections import OrderedDict

import numpy as np

# Published-leaderboard reference, by dataset — only used to print a "gap" line. For a
# TPNet run this is a reproduction reference (this run vs the published TPNet number).
LEADERBOARD_REF = {
    "tgbl-wiki": {"name": "TPNet (published)", "test": 0.827, "val": 0.842},
}


# ──────────────────────────────────────────────────────────────────────────
# TGB MRR — per-query reciprocal rank (matches tgb.linkproppred.evaluate.Evaluator)
# ──────────────────────────────────────────────────────────────────────────
def tgb_reciprocal_ranks(y_pred_pos: np.ndarray, y_pred_neg: np.ndarray) -> np.ndarray:
    """y_pred_pos [B], y_pred_neg [B, num_neg] -> reciprocal rank [B].

    Replicates TGB's `_eval_hits_and_mrr`: ties split the difference between the
    optimistic and pessimistic rank, so the batch mean of the returned array equals
    the Evaluator's reported `mrr` exactly.
    """
    pos = np.asarray(y_pred_pos, dtype=np.float64).reshape(-1, 1)
    neg = np.asarray(y_pred_neg, dtype=np.float64)
    optimistic_rank = (neg > pos).sum(axis=1)
    pessimistic_rank = (neg >= pos).sum(axis=1)
    ranking = 0.5 * (optimistic_rank + pessimistic_rank) + 1.0
    return 1.0 / ranking


# ──────────────────────────────────────────────────────────────────────────
# Analysis recorder — dedicated causal counters, queried pre-batch / updated post-batch.
# ──────────────────────────────────────────────────────────────────────────
class TestStratRecorder:
    """Dedicated strict-causal degree + undirected-pair-count counters.

    The model has no such channels; these exist only to label test positives. Pair count
    is held in a sparse dict keyed by the canonical undirected pair ``min*N+max`` so it
    scales from tgbl-wiki (~13 k pairs) to the large TGB datasets without an [N*N] blow-up.
    """

    def __init__(self, num_nodes: int):
        self.N = int(num_nodes)
        self.deg = np.zeros(self.N, dtype=np.int64)   # cumulative interactions/node
        self.pair_count = {}                          # canonical pair key -> count
        self.rows = []
        self._m = None

    def reset(self):
        self.deg[:] = 0
        self.pair_count.clear()
        self.rows = []

    def _canon(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        u = np.asarray(u, np.int64)
        v = np.asarray(v, np.int64)
        return np.minimum(u, v) * self.N + np.maximum(u, v)

    # --- strict-causal hooks (called by the eval loop) ---
    def before_batch(self, src, tgt):
        """Query the analysis counters for this batch's positives — PRE-update."""
        src = np.asarray(src, np.int64)
        tgt = np.asarray(tgt, np.int64)
        keys = self._canon(src, tgt)
        pc = np.fromiter((self.pair_count.get(int(k), 0) for k in keys),
                         dtype=np.int64, count=len(keys))
        self._m = {
            "u_deg": self.deg[src].copy(),
            "v_deg": self.deg[tgt].copy(),
            "pair_count": pc,
        }

    def on_positive(self, i: int, rr: float):
        m = self._m
        ud, vd = int(m["u_deg"][i]), int(m["v_deg"][i])
        pc = int(m["pair_count"][i])
        self.rows.append({
            "rr": float(rr), "u_deg": ud, "v_deg": vd,
            "u_seen": ud > 0, "v_seen": vd > 0,
            "pair_seen": pc > 0, "pair_count": pc,
        })

    def after_batch(self, src, tgt):
        """Update the analysis counters with this batch's edges (also used to seed)."""
        src = np.asarray(src, np.int64)
        tgt = np.asarray(tgt, np.int64)
        if src.size == 0:
            return
        np.add.at(self.deg, src, 1)
        np.add.at(self.deg, tgt, 1)
        keys = self._canon(src, tgt)
        for k in keys:
            ik = int(k)
            self.pair_count[ik] = self.pair_count.get(ik, 0) + 1


# ──────────────────────────────────────────────────────────────────────────
# Stratification (pure — same logic as tempest_walks/stratify.py)
# ──────────────────────────────────────────────────────────────────────────
def _row(rr, mask, name):
    cnt = int(mask.sum())
    n = rr.shape[0]
    if cnt == 0:
        return {"name": name, "count": 0, "fraction": 0.0, "mean_rr": 0.0,
                "hits1": 0.0, "hits10": 0.0, "contribution": 0.0}
    sub = rr[mask]
    frac = cnt / n
    mean = float(sub.mean())
    return {"name": name, "count": cnt, "fraction": frac, "mean_rr": mean,
            "hits1": float((sub >= 1.0 - 1e-9).mean()),
            "hits10": float((sub >= 0.1 - 1e-9).mean()),
            "contribution": frac * mean}


def stratify(rows):
    rr = np.array([r["rr"] for r in rows], dtype=np.float64)
    u_seen = np.array([r["u_seen"] for r in rows])
    v_seen = np.array([r["v_seen"] for r in rows])
    pair_seen = np.array([r["pair_seen"] for r in rows])
    u_deg = np.array([r["u_deg"] for r in rows], dtype=np.int64)
    n = rr.shape[0]

    both = u_seen & v_seen
    u_ind = (~u_seen) & v_seen      # u inductive (unseen), v seen
    v_ind = u_seen & (~v_seen)
    both_ind = (~u_seen) & (~v_seen)

    transduct = [
        _row(rr, both, "both-seen"),
        _row(rr, u_ind, "u-only-inductive"),
        _row(rr, v_ind, "v-only-inductive"),
        _row(rr, both_ind, "both-inductive"),
    ]
    pair = [
        _row(rr, pair_seen, "repeat-pair"),
        _row(rr, ~pair_seen, "new-pair"),
    ]
    deg_buckets = OrderedDict([
        ("deg=0", u_deg == 0), ("deg=1", u_deg == 1),
        ("deg 2-5", (u_deg >= 2) & (u_deg <= 5)),
        ("deg 6-20", (u_deg >= 6) & (u_deg <= 20)),
        ("deg 21-100", (u_deg >= 21) & (u_deg <= 100)),
        ("deg >100", u_deg > 100),
    ])
    src_deg = [_row(rr, m, name) for name, m in deg_buckets.items()]

    cross = []
    for pname, pmask in [("repeat", pair_seen), ("new", ~pair_seen)]:
        for tname, tmask in [("both-seen", both), ("u-only-ind", u_ind),
                             ("v-only-ind", v_ind), ("both-ind", both_ind)]:
            cross.append(_row(rr, pmask & tmask, f"{pname} x {tname}"))

    both_seen_mean = transduct[0]["mean_rr"]
    return {
        "overall": float(rr.mean()), "n": n, "both_seen_mean": both_seen_mean,
        "transductivity": transduct, "pair_recurrence": pair,
        "source_degree": src_deg, "crosstab_pair_x_transductivity": cross,
    }


def headroom(strata):
    """For each weak stratum (mean_rr < overall), Δ-overall-MRR if lifted to each
    target = fraction · max(0, target − mean_rr)."""
    targets = {"0.30": 0.30, "0.60": 0.60,
               "both-seen": strata["both_seen_mean"]}
    overall = strata["overall"]
    out = []
    seen = set()
    for part in ("transductivity", "pair_recurrence", "crosstab_pair_x_transductivity"):
        for s in strata[part]:
            if s["count"] == 0 or s["mean_rr"] >= overall or s["name"] in seen:
                continue
            seen.add(s["name"])
            out.append({
                "stratum": s["name"], "fraction": s["fraction"],
                "mean_rr": s["mean_rr"], "count": s["count"],
                "deltas": {k: s["fraction"] * max(0.0, t - s["mean_rr"])
                           for k, t in targets.items()},
            })
    out.sort(key=lambda r: r["deltas"]["both-seen"], reverse=True)
    return out


# ──────────────────────────────────────────────────────────────────────────
# Emit
# ──────────────────────────────────────────────────────────────────────────
def _table(rows):
    head = "| stratum | count | frac | mean_rr | hits@1 | hits@10 | contrib |\n"
    head += "|---|---|---|---|---|---|---|\n"
    for s in rows:
        head += (f"| {s['name']} | {s['count']:,} | {s['fraction']:.3f} | "
                 f"{s['mean_rr']:.4f} | {s['hits1']:.3f} | {s['hits10']:.3f} | "
                 f"{s['contribution']:.4f} |\n")
    return head


def emit_md(strata, hr, meta, ref=None):
    gap_line = ""
    if ref is not None:
        g_test = ref["test"] - strata["overall"]
        gap_line = (f"- **{ref['name']} ref: test {ref['test']} / val {ref['val']}  →  "
                    f"test gap ≈ {g_test:+.4f}**\n")
    md = f"""# {meta['dataset']} test-set MRR stratification

**Model:** {meta.get('model', 'model')}.
seed {meta['seed']}, batch_size {meta['batch_size']}.

- **test MRR (this stratified run): {strata['overall']:.4f}** over {strata['n']:,} positives
{gap_line}## 1. Transductivity (endpoint seen in any prior edge)
{_table(strata['transductivity'])}
## 2. Pair recurrence
{_table(strata['pair_recurrence'])}
## 3. Source-degree buckets (u cumulative interactions)
{_table(strata['source_degree'])}
## 4. Cross-tab: pair-recurrence × transductivity (decisive)
{_table(strata['crosstab_pair_x_transductivity'])}
## Headroom sizing — Δ overall-MRR if the weak stratum's mean_rr were lifted

| stratum | frac | mean_rr | →0.30 | →0.60 | →both-seen ({strata['both_seen_mean']:.3f}) |
|---|---|---|---|---|---|
"""
    for h in hr:
        d = h["deltas"]
        md += (f"| {h['stratum']} | {h['fraction']:.3f} | {h['mean_rr']:.4f} | "
               f"{d['0.30']:+.4f} | {d['0.60']:+.4f} | {d['both-seen']:+.4f} |\n")
    return md


# ──────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────
def build_seeded_recorder(num_nodes, *seed_datas):
    """Create a recorder and seed its counters over the given Data splits (train, val)
    in order, so the test eval starts from the correct strict-causal state."""
    rec = TestStratRecorder(num_nodes)
    rec.reset()
    for data in seed_datas:
        rec.after_batch(data.src_node_ids, data.dst_node_ids)
    return rec


def finalize_and_write(rec, meta, expected_test_mrr=None, out_dir="logs/stratify",
                       logger=None):
    """Stratify the recorder's captured rows, run sanity checks, write md+json.
    Returns (strata, headroom)."""
    strata = stratify(rec.rows)
    hr = headroom(strata)

    # ── Sanity: capture matches the Evaluator and partitions reconstruct the mean ──
    if expected_test_mrr is not None:
        assert abs(strata["overall"] - expected_test_mrr) < 1e-4, \
            f"capture incomplete: {strata['overall']} vs {expected_test_mrr}"
    for part in ("transductivity", "pair_recurrence", "source_degree",
                 "crosstab_pair_x_transductivity"):
        prows = strata[part]
        assert sum(s["count"] for s in prows) == strata["n"], f"{part} counts != total"
        recon = sum(s["contribution"] for s in prows)
        assert abs(recon - strata["overall"]) < 1e-4, f"{part} reconstruct {recon}"

    msg = f"stratify sanity OK — test MRR {strata['overall']:.4f} over {strata['n']:,} positives"
    print(msg)
    if logger is not None:
        logger.info(msg)

    ref = LEADERBOARD_REF.get(meta["dataset"])
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{meta['dataset']}_seed{meta['seed']}_strata"
    (out / f"{stem}.md").write_text(emit_md(strata, hr, meta, ref=ref))
    json.dump({"config": meta, "test_mrr_stratified": strata["overall"],
               "n_positives": strata["n"], "leaderboard_ref": ref,
               "strata": {k: strata[k] for k in
                          ("transductivity", "pair_recurrence", "source_degree",
                           "crosstab_pair_x_transductivity")},
               "both_seen_mean": strata["both_seen_mean"], "headroom": hr},
              open(out / f"{stem}.json", "w"), indent=2)
    wrote = f"wrote {out}/{stem}.{{md,json}}"
    print(wrote)
    if logger is not None:
        logger.info(wrote)
    return strata, hr
