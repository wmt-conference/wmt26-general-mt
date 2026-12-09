import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import collections
import importlib.util
import json
import math
import multiprocessing
import statistics
import sys
import time
import warnings

import numpy as np
import scipy.stats
import typst

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)
import utils

_spec = importlib.util.spec_from_file_location("analysis04", os.path.join(BASE_DIR, "04-analysis.py"))
analysis04 = importlib.util.module_from_spec(_spec)
sys.modules["analysis04"] = analysis04
_spec.loader.exec_module(analysis04)

MODEL_OVERRIDES = {
    "Grial-SalamandraTA7bFFT": {"open_lookup": "SalamandraTA7bFFT"},
    "VoxNexus_V1": {"display": "[Anonymous]"},
}


def fit_f5_with_rectified_scores(d, aux, student_nu=4.0, tau_beta=0.5, nu0=10.0, n_iter=15, lam=1e-2):
    """Exact F5_biv_rank_prec_t fit returning (theta_full, y_rect_obs, w_rect_obs)."""
    n_m, n_u, n_s = aux["n_m"], aux["n_u"], aux["n_s"]
    obs_m = d["obs_model"]
    obs_s = d["obs_screen"]
    obs_u = d["obs_user"]
    scr_u = d["scr_user"]
    k_scr = d["scr_len"].astype(np.float64)
    dof_scr = np.maximum(k_scr - 1.0, 1.0)

    w_scr = np.ones(n_s, dtype=np.float64)
    w_base = w_scr * analysis04._timing_weights(d)
    w_obs_base = w_base[obs_s]
    tot_w = max(w_obs_base.sum(), 1.0)
    dof_u = np.bincount(obs_u, weights=w_obs_base * (k_scr[obs_s] - 1.0) / np.maximum(k_scr[obs_s], 1.0), minlength=n_u)

    y_raw = d["obs_score"]
    y1 = analysis04._blom_transform(y_raw)
    sp_raw = -np.log1p(1.5 * d["obs_minor"].astype(np.float64) + 8.0 * d["obs_major"].astype(np.float64))
    y2 = analysis04._rescale_to_score_std(sp_raw, y1) if np.std(sp_raw) > 1e-6 else np.zeros_like(y1)

    y1_c = analysis04._screen_center(y1, d, aux)
    y2_c = analysis04._screen_center(y2, d, aux)

    theta = analysis04._solve_screen_laplacian(y1_c, d, aux, w_base, w_base, lam=lam)
    theta = np.nan_to_num(theta, nan=0.0)
    th_c = analysis04._screen_center(theta[obs_m], d, aux)

    b1 = np.ones(n_u, dtype=np.float64)
    b2 = np.ones(n_u, dtype=np.float64)
    s1_sq = np.full(n_u, max(float((w_obs_base * (y1_c - th_c) ** 2).sum() / tot_w), 1.0))
    s2_sq = np.full(n_u, max(float((w_obs_base * (y2_c - th_c) ** 2).sum() / tot_w), 1.0))
    v1_scr = np.ones(n_s, dtype=np.float64)
    v2_scr = np.ones(n_s, dtype=np.float64)
    prior_prec = 1.0 / (tau_beta ** 2)

    for _ in range(n_iter):
        r1 = y1_c - b1[obs_u] * th_c
        r2 = y2_c - b2[obs_u] * th_c
        ss1 = np.bincount(obs_s, weights=r1 * r1, minlength=n_s)
        ss2 = np.bincount(obs_s, weights=r2 * r2, minlength=n_s)
        v1_scr = (student_nu + dof_scr) / (student_nu + ss1 / np.maximum(s1_sq[scr_u], 1e-6))
        v2_scr = (student_nu + dof_scr) / (student_nu + ss2 / np.maximum(s2_sq[scr_u], 1e-6))

        w1_s = w_base * v1_scr / np.maximum(s1_sq[scr_u], 1e-6)
        w2_s = w_base * v2_scr / np.maximum(s2_sq[scr_u], 1e-6)
        b2_s = b2[scr_u]

        w_L = w1_s + w2_s * (b2_s ** 2)
        y_comb_rhs_obs = w1_s[obs_s] * y1_c + w2_s[obs_s] * b2[obs_u] * y2_c
        theta_new = analysis04._solve_screen_laplacian(y_comb_rhs_obs, d, aux, w_L, np.ones(n_s, dtype=np.float64), lam=lam)
        if np.all(np.isnan(theta_new)):
            break
        theta = np.nan_to_num(theta_new, nan=0.0)
        th_c = analysis04._screen_center(theta[obs_m], d, aux)

        w1_o = w_base[obs_s] * v1_scr[obs_s]
        w2_o = w_base[obs_s] * v2_scr[obs_s]
        b2 = np.clip(
            np.bincount(obs_u, weights=w2_o * th_c * y2_c, minlength=n_u)
            / np.maximum(np.bincount(obs_u, weights=w2_o * th_c * th_c, minlength=n_u) + s2_sq * prior_prec, 1e-8),
            0.0, 3.0
        )

        r1 = y1_c - th_c
        r2 = y2_c - b2[obs_u] * th_c
        ssr1 = np.bincount(obs_u, weights=w1_o * r1 * r1, minlength=n_u)
        ssr2 = np.bincount(obs_u, weights=w2_o * r2 * r2, minlength=n_u)
        s1_0 = max(float((w1_o * r1 * r1).sum() / max(dof_u.sum(), 1.0)), 1e-3)
        s2_0 = max(float((w2_o * r2 * r2).sum() / max(dof_u.sum(), 1.0)), 1e-3)
        s1_sq = (ssr1 + nu0 * s1_0) / (dof_u + nu0)
        s2_sq = (ssr2 + nu0 * s2_0) / (dof_u + nu0)

    # Anchor theta to global raw mean
    m_w_raw = np.bincount(obs_m, weights=w_scr[obs_s], minlength=n_m)
    theta_out = np.where(m_w_raw > 0, theta, np.nan)
    if np.any(m_w_raw > 0):
        g_mean = float(y_raw.mean())
        theta_out = theta_out - np.nanmean(theta_out) + g_mean

    # Final screen weights and exact rectified per-observation scores
    w1_s = w_base * v1_scr / np.maximum(s1_sq[scr_u], 1e-6)
    w2_s = w_base * v2_scr / np.maximum(s2_sq[scr_u], 1e-6)
    W_s = w1_s + w2_s * (b2[scr_u] ** 2)

    th_f = np.nan_to_num(theta_out, nan=0.0)
    th_scr_mean = np.bincount(obs_s, weights=th_f[obs_m], minlength=n_s) / np.maximum(k_scr, 1.0)
    y_rect = th_scr_mean[obs_s] + (w1_s[obs_s] * y1_c + w2_s[obs_s] * b2[obs_u] * y2_c) / np.maximum(W_s[obs_s], 1e-12)
    return theta_out, y_rect, W_s[obs_s]


def is_significantly_better_02b(scores_a, scores_b, n_resamples=100, rng=None):
    """Exact replica of 02b-analyze_results.py is_significantly_better."""
    both = (~np.isnan(scores_a)) & (~np.isnan(scores_b))
    diffs = scores_a[both] - scores_b[both]
    valid_a = scores_a[~np.isnan(scores_a)]
    valid_b = scores_b[~np.isnan(scores_b)]

    if len(diffs) >= 2 and np.any(diffs > 0):
        try:
            res_paired = scipy.stats.bootstrap(
                (diffs,),
                statistic=np.mean,
                vectorized=True,
                n_resamples=n_resamples,
                confidence_level=0.95,
                alternative="greater",
                random_state=rng,
            )
            if res_paired.confidence_interval.low > 0:
                return True
        except ValueError:
            pass

    if len(valid_a) >= 2 and len(valid_b) >= 2:
        def ind_mean_diff(x, y, axis=-1):
            return np.mean(x, axis=axis) - np.mean(y, axis=axis)

        try:
            res_ind = scipy.stats.bootstrap(
                (valid_a, valid_b),
                statistic=ind_mean_diff,
                vectorized=True,
                n_resamples=n_resamples,
                confidence_level=0.95,
                alternative="greater",
                random_state=rng,
            )
            if res_ind.confidence_interval.low > 0:
                return True
        except ValueError:
            pass

    return False


def _fit_lp_worker(args):
    lp_name, d = args
    aux = analysis04.precompute_lp_aux(d)
    theta_full, y_rect, w_rect = fit_f5_with_rectified_scores(d, aux)

    n_m = aux["n_m"]
    n_i = aux["n_i"]
    obs_m = d["obs_model"]
    obs_i = d["obs_item"]

    # Weighted mean per (model, item) matching 02b's data_model_item_avg matrix
    im_wsum = np.zeros((n_m, n_i), dtype=np.float64)
    im_ysum = np.zeros((n_m, n_i), dtype=np.float64)
    np.add.at(im_wsum, (obs_m, obs_i), w_rect)
    np.add.at(im_ysum, (obs_m, obs_i), w_rect * y_rect)
    mat = np.where(im_wsum > 0, im_ysum / np.maximum(im_wsum, 1e-12), np.nan)

    rng = np.random.default_rng(0)
    sig_mat = np.zeros((n_m, n_m), dtype=bool)
    for a in range(n_m):
        if np.isnan(theta_full[a]):
            continue
        for b in range(n_m):
            if a == b or np.isnan(theta_full[b]):
                continue
            sig_mat[a, b] = is_significantly_better_02b(mat[a], mat[b], n_resamples=100, rng=rng)

    # Distinct docs annotated per model
    item_docs = [it.rsplit("_###_", 1)[0] for it in d["items"]]
    model_docs = collections.defaultdict(set)
    for m_idx, it_idx in zip(obs_m, obs_i):
        model_docs[int(m_idx)].add(item_docs[int(it_idx)])
    doc_counts = [len(model_docs[m]) for m in range(n_m)]
    return lp_name, d["models"], theta_full, sig_mat, doc_counts


def compile_experimental():
    t0 = time.time()
    parsed = analysis04.parse_and_cache()

    with open("../wmt26_participants.jsonl", "r") as f:
        participants = [json.loads(line) for line in f]
        participants_open = {
            x["System name (short, to be used in the overview paper)"]: (
                x["Track"] == "Constrained open weights track (max 20B parameters; I will relase the model weights)"
            )
            for x in participants
        }

    def format_model(model):
        overrides = MODEL_OVERRIDES.get(model, {})
        is_open = participants_open.get(overrides.get("open_lookup", model), False)
        return overrides.get("display", model.replace("7bFFT", "")) + (" OPEN" if is_open else "")

    out_perlang = "computed_experimental/results_perlang"
    os.makedirs(out_perlang, exist_ok=True)

    lp_names = sorted(parsed.keys(), key=lambda k: -len(parsed[k]["scr_user"]))
    tasks = [(lp, parsed[lp]) for lp in lp_names]
    n_workers = min(len(tasks), max(1, os.cpu_count() - 1))
    with multiprocessing.Pool(n_workers) as pool:
        lp_results = pool.map(_fit_lp_worker, tasks)
    lp_results.sort(key=lambda x: x[0])

    data_global = collections.defaultdict(lambda: collections.defaultdict(lambda: -100))
    tot_local = 0
    tot_global = 0

    for lp_name, models, theta_full, sig_mat, doc_counts in lp_results:
        lang1, lang2 = [utils.LANG_TO_NAME[lang] for lang in lp_name.split("---")]
        valid = np.where(~np.isnan(theta_full))[0]
        order = valid[np.argsort(-theta_full[valid])]
        M = len(order)

        data_typst = []
        for rank_i, m_idx in enumerate(order):
            disp_model = format_model(models[m_idx])
            score_val = float(np.clip(theta_full[m_idx], 0.0, 100.0))
            data_global[disp_model][f"{lang1}---{lang2}"] = score_val

            if rank_i < M - 1:
                sig_local = bool(sig_mat[order[rank_i], order[rank_i + 1]])
                up = order[:rank_i + 1]
                dn = order[rank_i + 1:]
                sig_global = bool(np.all(sig_mat[np.ix_(up, dn)]))
                tot_local += int(sig_local)
                tot_global += int(sig_global)
            else:
                sig_local = False
                sig_global = False

            rank_top = rank_i
            while rank_top > 0 and not sig_mat[order[rank_top - 1], order[rank_i]]:
                rank_top -= 1

            rank_bottom = rank_i
            while rank_bottom < M - 1 and not sig_mat[order[rank_i], order[rank_bottom + 1]]:
                rank_bottom += 1

            data_typst.append({
                "model": disp_model,
                "scores_seg": [],
                "scores_doc": [1.0] * doc_counts[m_idx],
                "scores_mean": score_val,
                "rank_top": rank_top + 1,
                "rank_bottom": rank_bottom + 1,
                "cluster": (
                    "nothing" if rank_i == M - 1 else
                    "yes_cluster" if sig_global else
                    "yes_local" if sig_local else
                    "nothing"
                ),
            })

        typst.compile(
            input="02-template-perlang.typ",
            sys_inputs={
                "data": json.dumps(data_typst),
                "langs": json.dumps(f"{lang1}---{lang2}"),
            },
            output=f"{out_perlang}/{lp_name}.pdf",
        )

    langs_all = list({lang for model in data_global for lang in data_global[model]})
    langs_all.sort(
        key=lambda x: statistics.mean([data_global[model][x] for model in data_global if data_global[model][x] != -100]),
        reverse=True,
    )
    data_global_flat = [
        [model, {lang: data_global[model][lang] for lang in langs_all}]
        for model in data_global
    ]
    model_average_rank = {
        model: statistics.mean([
            sum(
                1 for other_model in data_global
                if data_global[other_model][lang] > data_global[model][lang]
            ) / len([
                other_model for other_model in data_global
                if data_global[other_model][lang] != -100
            ])
            for lang in langs_all
            if data_global[model][lang] != -100
        ])
        for model in data_global
    }
    data_global_flat.sort(key=lambda x: model_average_rank[x[0]])

    typst.compile(
        input="02-template-global.typ",
        sys_inputs={
            "data": json.dumps(data_global_flat),
            "data_rank": json.dumps({m: r * len(model_average_rank) for m, r in model_average_rank.items()}),
        },
        output="computed_experimental/results_global.pdf",
    )

    print(f"Compiled 23 per-LP PDFs + results_global.pdf (02b significance test) in {time.time() - t0:.1f}s")
    print(f"Total clusters under legacy 02b test: global={tot_global}, local={tot_local} (vs compiled/ baseline: global=157, local=207)")


if __name__ == "__main__":
    compile_experimental()
