import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import collections
import csv
import itertools
import json
import math
import multiprocessing
import pickle
import time
import warnings

import numpy as np
import scipy.optimize
import scipy.special
import scipy.stats
from scipy import sparse
from scipy.sparse.linalg import lsqr

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

CACHE_PATH = "data/_parsed_cache.pkl"
IDLE_CAP_SECONDS = 60


# =============================================================================
# Phase 1: Parsing & Caching
# =============================================================================

def line_duration(line):
    times = sorted(a["time"] for a in line.get("actions", []))
    if len(times) < 2:
        return None
    return sum(min(t2 - t1, IDLE_CAP_SECONDS) for t1, t2 in zip(times, times[1:]))


def parse_and_cache(force=False):
    if not force and os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "rb") as f:
            return pickle.load(f)

    t0 = time.time()
    with open("data/annotations.json", "r") as f:
        raw = json.load(f)

    parsed = {}
    for langs, data_local in raw.items():
        if not data_local:
            continue

        data_new_user = collections.defaultdict(list)
        attn_user = collections.defaultdict(list)
        for line in data_local:
            uid = line["user_id"]
            if line["annotation"] == "__RESET__":
                data_new_user[uid] = []
                attn_user[uid] = []
            elif "item_id" not in line["item"][0]:
                attn_user[uid].append(line)
            elif line["item"][0]["item_id"].startswith("attention_check_"):
                attn_user[uid].append(line)
            elif "_#_tutorial_#_" in line["item"][0]["item_id"]:
                pass
            else:
                data_new_user[uid].append(line)

        lines = [line for user_lines in data_new_user.values() for line in user_lines]
        if not lines:
            continue

        users = sorted({line["user_id"] for line in lines})
        user_to_idx = {u: i for i, u in enumerate(users)}

        models_set = set()
        items_set = set()
        for line in lines:
            for item_ann, item in zip(line["annotation"], line["item"]):
                items_set.add(item["item_id"])
                for m in item_ann:
                    models_set.add(m)
        models = sorted(models_set)
        model_to_idx = {m: i for i, m in enumerate(models)}
        items = sorted(items_set)
        item_to_idx = {it: i for i, it in enumerate(items)}

        user_attn_pass = np.zeros(len(users), dtype=np.int32)
        user_attn_total = np.zeros(len(users), dtype=np.int32)
        for uid, alines in attn_user.items():
            if uid not in user_to_idx:
                continue
            u_idx = user_to_idx[uid]
            for aline in alines:
                for item_ann, item in zip(aline["annotation"], aline["item"]):
                    val = item.get("validation")
                    if not isinstance(val, dict) or not val:
                        continue
                    passed = True
                    checked_any = False
                    for m_good, rule in val.items():
                        if isinstance(rule, dict) and "score_greaterthan" in rule:
                            m_bad = rule["score_greaterthan"]
                            if m_good in item_ann and m_bad in item_ann:
                                checked_any = True
                                if not (item_ann[m_good]["score"] > item_ann[m_bad]["score"]):
                                    passed = False
                    if checked_any:
                        user_attn_total[u_idx] += 1
                        if passed:
                            user_attn_pass[u_idx] += 1

        scr_user, scr_item, scr_line, scr_sec, scr_start, scr_len = [], [], [], [], [], []
        obs_model, obs_score, obs_minor, obs_major, obs_screen, obs_user, obs_item = [], [], [], [], [], [], []

        for line_i, line in enumerate(lines):
            u_idx = user_to_idx[line["user_id"]]
            dur = line_duration(line)
            n_mod_segs = sum(len(ia) for ia in line["annotation"])
            sec_per_seg = (dur / n_mod_segs) if (dur is not None and n_mod_segs > 0) else float("nan")
            for item_ann, item in zip(line["annotation"], line["item"]):
                s_idx = len(scr_user)
                it_idx = item_to_idx[item["item_id"]]
                scr_user.append(u_idx)
                scr_item.append(it_idx)
                scr_line.append(line_i)
                scr_sec.append(sec_per_seg)
                scr_start.append(len(obs_model))
                scr_len.append(len(item_ann))
                for m, ann_obj in item_ann.items():
                    obs_model.append(model_to_idx[m])
                    obs_score.append(float(ann_obj["score"]))
                    spans = ann_obj.get("error_spans") or []
                    n_min = 0
                    n_maj = 0
                    for sp in spans:
                        sev = sp.get("severity")
                        if sev == "minor":
                            n_min += 1
                        elif sev == "major":
                            n_maj += 1
                    obs_minor.append(n_min)
                    obs_major.append(n_maj)
                    obs_screen.append(s_idx)
                    obs_user.append(u_idx)
                    obs_item.append(it_idx)

        lp_name = langs.removesuffix(" v3")
        parsed[lp_name] = {
            "raw_key": langs,
            "users": users,
            "models": models,
            "items": items,
            "user_attn_pass": user_attn_pass,
            "user_attn_total": user_attn_total,
            "scr_user": np.array(scr_user, dtype=np.int32),
            "scr_item": np.array(scr_item, dtype=np.int32),
            "scr_line": np.array(scr_line, dtype=np.int32),
            "scr_sec": np.array(scr_sec, dtype=np.float32),
            "scr_start": np.array(scr_start, dtype=np.int32),
            "scr_len": np.array(scr_len, dtype=np.int32),
            "obs_model": np.array(obs_model, dtype=np.int32),
            "obs_score": np.array(obs_score, dtype=np.float64),
            "obs_minor": np.array(obs_minor, dtype=np.int16),
            "obs_major": np.array(obs_major, dtype=np.int16),
            "obs_screen": np.array(obs_screen, dtype=np.int32),
            "obs_user": np.array(obs_user, dtype=np.int32),
            "obs_item": np.array(obs_item, dtype=np.int32),
        }

    with open(CACHE_PATH, "wb") as f:
        pickle.dump(parsed, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Parsed and cached {len(parsed)} LPs in {time.time() - t0:.1f}s")
    return parsed


# =============================================================================
# Precomputed Pairwise Index Helper (for fast 02a & Crowd-BT)
# =============================================================================

def precompute_lp_aux(d):
    """Precompute flat within-screen pair arrays and item-model flat keys."""
    n_m = len(d["models"])
    n_u = len(d["users"])
    n_i = len(d["items"])
    n_s = len(d["scr_user"])

    # Flat (item, model) index
    im_key = d["obs_item"].astype(np.int64) * n_m + d["obs_model"].astype(np.int64)
    uniq_im, inv_im = np.unique(im_key, return_inverse=True)
    im_model = (uniq_im % n_m).astype(np.int32)
    orig_im_cnt = np.bincount(inv_im, minlength=len(uniq_im)).astype(np.float64)

    # All within-screen pairs (idx_a, idx_b, scr_idx)
    len3 = d["scr_len"] == 3
    starts3 = d["scr_start"][len3]
    s_idx3 = np.where(len3)[0]
    p_a_list = [starts3, starts3, starts3 + 1]
    p_b_list = [starts3 + 1, starts3 + 2, starts3 + 2]
    p_s_list = [s_idx3, s_idx3, s_idx3]

    other = np.where(~len3)[0]
    if len(other) > 0:
        oa, ob, os_ = [], [], []
        for si in other:
            st = int(d["scr_start"][si])
            k = int(d["scr_len"][si])
            for i in range(k):
                for j in range(i + 1, k):
                    oa.append(st + i)
                    ob.append(st + j)
                    os_.append(si)
        if oa:
            p_a_list.append(np.array(oa, dtype=np.int32))
            p_b_list.append(np.array(ob, dtype=np.int32))
            p_s_list.append(np.array(os_, dtype=np.int32))

    pair_a = np.concatenate(p_a_list)
    pair_b = np.concatenate(p_b_list)
    pair_s = np.concatenate(p_s_list)
    pair_u = d["scr_user"][pair_s]

    # Unique (user, line) mapping for fast 02a >=3 lines check under screen weights
    ul_key = d["scr_user"].astype(np.int64) * (int(d["scr_line"].max()) + 1) + d["scr_line"].astype(np.int64)
    _, ul_inv = np.unique(ul_key, return_inverse=True)
    # Map each unique ul to its user
    n_ul = int(ul_inv.max()) + 1
    ul_user = np.zeros(n_ul, dtype=np.int32)
    ul_user[ul_inv] = d["scr_user"]

    # Precompute pair outcome indices for fast Crowd-BT / ordinal methods (no np.unique in bootstrap!)
    obs_m = d["obs_model"]
    obs_y = d["obs_score"]
    p_ma = obs_m[pair_a]
    p_mb = obs_m[pair_b]
    p_sa = obs_y[pair_a]
    p_sb = obs_y[pair_b]
    diff_m = p_ma != p_mb
    strict_mask = diff_m & (p_sa != p_sb)
    tie_mask = diff_m & (p_sa == p_sb)

    # Strict pairs
    s_a_wins = p_sa[strict_mask] > p_sb[strict_mask]
    bt_win_m = np.where(s_a_wins, p_ma[strict_mask], p_mb[strict_mask]).astype(np.int32)
    bt_los_m = np.where(s_a_wins, p_mb[strict_mask], p_ma[strict_mask]).astype(np.int32)
    bt_win_u = pair_u[strict_mask].astype(np.int32)
    bt_win_s = pair_s[strict_mask].astype(np.int32)
    if len(bt_win_m) > 0:
        d_key = bt_win_m.astype(np.int64) * n_m + bt_los_m.astype(np.int64)
        uniq_d, bt_inv_d = np.unique(d_key, return_inverse=True)
        bt_d_wm = (uniq_d // n_m).astype(np.int32)
        bt_d_lm = (uniq_d % n_m).astype(np.int32)
        bt_inv_d = bt_inv_d.astype(np.int32)
    else:
        bt_d_wm = np.array([], dtype=np.int32)
        bt_d_lm = np.array([], dtype=np.int32)
        bt_inv_d = np.array([], dtype=np.int32)

    # Tie pairs
    bt_tie_ma = p_ma[tie_mask].astype(np.int32)
    bt_tie_mb = p_mb[tie_mask].astype(np.int32)
    bt_tie_s = pair_s[tie_mask].astype(np.int32)
    bt_tie_u = pair_u[tie_mask].astype(np.int32)
    if len(bt_tie_ma) > 0:
        t_key = bt_tie_ma.astype(np.int64) * n_m + bt_tie_mb.astype(np.int64)
        uniq_t, bt_inv_t = np.unique(t_key, return_inverse=True)
        bt_t_ma = (uniq_t // n_m).astype(np.int32)
        bt_t_mb = (uniq_t % n_m).astype(np.int32)
        bt_inv_t = bt_inv_t.astype(np.int32)
    else:
        bt_t_ma = np.array([], dtype=np.int32)
        bt_t_mb = np.array([], dtype=np.int32)
        bt_inv_t = np.array([], dtype=np.int32)

    return {
        "n_m": n_m,
        "n_u": n_u,
        "n_i": n_i,
        "n_s": n_s,
        "n_im": len(uniq_im),
        "inv_im": inv_im.astype(np.int32),
        "im_model": im_model,
        "orig_im_cnt": orig_im_cnt,
        "pair_a": pair_a,
        "pair_b": pair_b,
        "pair_s": pair_s,
        "pair_u": pair_u,
        "ul_inv": ul_inv.astype(np.int32),
        "ul_user": ul_user,
        "n_ul": n_ul,
        "bt_win_m": bt_win_m,
        "bt_los_m": bt_los_m,
        "bt_win_u": bt_win_u,
        "bt_win_s": bt_win_s,
        "bt_d_wm": bt_d_wm,
        "bt_d_lm": bt_d_lm,
        "bt_inv_d": bt_inv_d,
        "bt_t_ma": bt_t_ma,
        "bt_t_mb": bt_t_mb,
        "bt_inv_t": bt_inv_t,
        "bt_tie_s": bt_tie_s,
        "bt_tie_u": bt_tie_u,
    }


def _agg_item_then_model(y_obs, w_obs, aux):
    """Exact 02b aggregation on full data, with proper multiplicity weighting under bootstrap."""
    n_im = aux["n_im"]
    n_m = aux["n_m"]
    inv_im = aux["inv_im"]
    im_w = np.bincount(inv_im, weights=w_obs, minlength=n_im)
    im_y = np.bincount(inv_im, weights=w_obs * y_obs, minlength=n_im)
    active = im_w > 0
    im_mean = np.zeros(n_im, dtype=np.float64)
    im_mean[active] = im_y[active] / im_w[active]

    # Weight each (item, model) by its resampled multiplicity relative to its original count
    # On full data (w_obs == 1), im_w / orig_im_cnt == 1.0 identically (exact 02b match).
    # Under bootstrap, multiplicity is preserved so variance is not underestimated.
    item_mult = im_w[active] / aux["orig_im_cnt"][active]
    m_w = np.bincount(aux["im_model"][active], weights=item_mult, minlength=n_m)
    m_sum = np.bincount(aux["im_model"][active], weights=item_mult * im_mean[active], minlength=n_m)
    theta = np.full(n_m, np.nan, dtype=np.float64)
    ok = m_w > 0
    theta[ok] = m_sum[ok] / m_w[ok]
    return theta


def _compute_02a_ban_mask(d, aux, w_scr):
    """Vectorized exact replica of 02a-filter_data.py user banlist under screen weights."""
    n_m = aux["n_m"]
    n_u = aux["n_u"]
    w_obs = w_scr[d["obs_screen"]]
    obs_m = d["obs_model"]
    obs_y = d["obs_score"]

    # Weighted count, mean, sample variance (ddof=1) per model
    m_w = np.bincount(obs_m, weights=w_obs, minlength=n_m)
    valid_m = m_w > 10.0
    m_sum = np.bincount(obs_m, weights=w_obs * obs_y, minlength=n_m)
    mu = np.zeros(n_m, dtype=np.float64)
    mu[valid_m] = m_sum[valid_m] / m_w[valid_m]
    m_ss = np.bincount(obs_m, weights=w_obs * (obs_y - mu[obs_m]) ** 2, minlength=n_m)
    var = np.zeros(n_m, dtype=np.float64)
    var[valid_m] = m_ss[valid_m] / np.maximum(m_w[valid_m] - 1.0, 1.0)

    # Distinct active lines per user
    ul_w = np.bincount(aux["ul_inv"], weights=w_scr, minlength=aux["n_ul"])
    user_line_cnt = np.bincount(aux["ul_user"], weights=(ul_w > 0).astype(np.float64), minlength=n_u)

    # Pairwise 2^logprob
    pw = w_scr[aux["pair_s"]]
    ma = obs_m[aux["pair_a"]]
    mb = obs_m[aux["pair_b"]]
    sa = obs_y[aux["pair_a"]]
    sb = obs_y[aux["pair_b"]]
    ok = (pw > 0) & valid_m[ma] & valid_m[mb] & (ma != mb)

    u_psum = np.zeros(n_u, dtype=np.float64)
    u_pcnt = np.zeros(n_u, dtype=np.float64)
    if np.any(ok):
        ma_o, mb_o = ma[ok], mb[ok]
        pw_o = pw[ok]
        pu_o = aux["pair_u"][ok]
        lp = -((sa[ok] - sb[ok] - (mu[ma_o] - mu[mb_o])) ** 2) / (2.0 * (var[ma_o] + var[mb_o]) + 1e-6)
        p = np.power(2.0, lp)
        np.add.at(u_psum, pu_o, pw_o * p)
        np.add.at(u_pcnt, pu_o, pw_o)

    banned = np.zeros(n_u, dtype=bool)
    check_u = (user_line_cnt >= 3) & (u_pcnt > 0)
    banned[check_u] = (u_psum[check_u] / u_pcnt[check_u]) < 0.75
    return banned


# =============================================================================
# Phase 2: Core 6-Method Ladder
# =============================================================================

def fit_m0_unfiltered(d, aux, w_scr, return_cal=False):
    w_obs = w_scr[d["obs_screen"]]
    theta = _agg_item_then_model(d["obs_score"], w_obs, aux)
    if not return_cal:
        return theta
    return theta, {"type": "identity", "kept_users": np.ones(aux["n_u"], dtype=bool)}


def fit_m1_baseline_02a(d, aux, w_scr, return_cal=False):
    banned = _compute_02a_ban_mask(d, aux, w_scr)
    w_scr_f = np.where(banned[d["scr_user"]], 0.0, w_scr)
    w_obs = w_scr_f[d["obs_screen"]]
    theta = _agg_item_then_model(d["obs_score"], w_obs, aux)
    if not return_cal:
        return theta
    return theta, {"type": "identity", "kept_users": ~banned}


def fit_m2_naive_zscore(d, aux, w_scr, return_cal=False):
    n_u = aux["n_u"]
    w_obs = w_scr[d["obs_screen"]]
    u = d["obs_user"]
    y = d["obs_score"]

    u_w = np.bincount(u, weights=w_obs, minlength=n_u)
    u_sum = np.bincount(u, weights=w_obs * y, minlength=n_u)
    u_mu = np.where(u_w > 0, u_sum / np.maximum(u_w, 1.0), 0.0)
    u_ss = np.bincount(u, weights=w_obs * (y - u_mu[u]) ** 2, minlength=n_u)
    u_std = np.where(u_w > 1.0, np.sqrt(u_ss / np.maximum(u_w, 1.0)), 1.0)
    u_std = np.maximum(u_std, 1.0)

    z = np.where(u_w[u] >= 2.0, (y - u_mu[u]) / u_std[u], 0.0)
    # Rescale globally to 0-100 scale (preserving affine invariance of rankings)
    tot_w = w_obs.sum()
    g_mu = (w_obs * y).sum() / max(tot_w, 1.0)
    g_std = math.sqrt((w_obs * (y - g_mu) ** 2).sum() / max(tot_w, 1.0))
    y_cal = g_mu + g_std * z

    theta = _agg_item_then_model(y_cal, w_obs, aux)
    if not return_cal:
        return theta
    return theta, {
        "type": "affine",
        "alpha": u_mu - g_mu * (u_std / max(g_std, 1e-6)),
        "beta": u_std / max(g_std, 1e-6),
        "kept_users": np.ones(n_u, dtype=bool),
        "u_mu": u_mu,
        "u_std": u_std,
        "g_mu": g_mu,
        "g_std": g_std,
    }


def _solve_additive_alternating(y, m, u, it, w, n_m, n_u, n_i,
                                lam_u=1.0, lam_i=1.0, lam_m=1e-4, n_iter=25):
    """Fast vectorized alternating ridge solver for y ~ theta_m + alpha_u + delta_i."""
    m_w = np.bincount(m, weights=w, minlength=n_m)
    u_w = np.bincount(u, weights=w, minlength=n_u)
    i_w = np.bincount(it, weights=w, minlength=n_i)
    tot_w = max(w.sum(), 1.0)

    theta = np.where(m_w > 0, np.bincount(m, weights=w * y, minlength=n_m) / np.maximum(m_w, 1.0), 0.0)
    alpha = np.zeros(n_u, dtype=np.float64)
    delta = np.zeros(n_i, dtype=np.float64)

    for _ in range(n_iter):
        # Update alpha_u
        res_u = y - theta[m] - delta[it]
        alpha = np.bincount(u, weights=w * res_u, minlength=n_u) / (u_w + lam_u)
        alpha -= (u_w * alpha).sum() / tot_w

        # Update delta_i
        res_i = y - theta[m] - alpha[u]
        delta = np.bincount(it, weights=w * res_i, minlength=n_i) / (i_w + lam_i)
        delta -= (i_w * delta).sum() / tot_w

        # Update theta_m
        res_m = y - alpha[u] - delta[it]
        theta = np.bincount(m, weights=w * res_m, minlength=n_m) / (m_w + lam_m)

    theta_out = np.where(m_w > 0, theta, np.nan)
    return theta_out, alpha, delta


def fit_m3_additive_re(d, aux, w_scr, return_cal=False, lam_u=1.0, lam_i=1.0):
    w_obs = w_scr[d["obs_screen"]]
    theta, alpha, delta = _solve_additive_alternating(
        d["obs_score"], d["obs_model"], d["obs_user"], d["obs_item"], w_obs,
        aux["n_m"], aux["n_u"], aux["n_i"], lam_u=lam_u, lam_i=lam_i, n_iter=25
    )
    if not return_cal:
        return theta
    return theta, {
        "type": "shift",
        "alpha": alpha,
        "kept_users": np.ones(aux["n_u"], dtype=bool),
    }


def fit_m4_dawid_skene_em(d, aux, w_scr, return_cal=False,
                          lam_i=1.0, tau_beta=0.5, nu0=10.0, n_iter=15):
    """Continuous Dawid-Skene EM: y = alpha_u + beta_u * (theta_m + delta_i) + eps, eps ~ N(0, sigma_u^2)."""
    y = d["obs_score"]
    m = d["obs_model"]
    u = d["obs_user"]
    it = d["obs_item"]
    w = w_scr[d["obs_screen"]]
    n_m, n_u, n_i = aux["n_m"], aux["n_u"], aux["n_i"]

    m_w_raw = np.bincount(m, weights=w, minlength=n_m)
    u_w_raw = np.bincount(u, weights=w, minlength=n_u)
    tot_w = max(w.sum(), 1.0)

    # Initialize from additive model
    theta, alpha, delta = _solve_additive_alternating(
        y, m, u, it, w, n_m, n_u, n_i, lam_u=1.0, lam_i=lam_i, n_iter=15
    )
    theta = np.nan_to_num(theta, nan=0.0)
    beta = np.ones(n_u, dtype=np.float64)

    res0 = y - alpha[u] - beta[u] * (theta[m] + delta[it])
    sigma0_sq = max(float((w * res0 ** 2).sum() / tot_w), 25.0)
    sigma_u_sq = np.full(n_u, sigma0_sq, dtype=np.float64)

    prior_beta_prec = 1.0 / (tau_beta ** 2)

    for _ in range(n_iter):
        inv_var = 1.0 / sigma_u_sq
        w_eff = w * inv_var[u]  # observation precision weight
        b_obs = beta[u]
        wb2 = w_eff * (b_obs ** 2)

        # Update theta_m and delta_i (2 inner coordinate steps)
        y_adj = y - alpha[u]
        m_den = np.bincount(m, weights=wb2, minlength=n_m) + 1e-4
        i_den = np.bincount(it, weights=wb2, minlength=n_i) + lam_i / max(sigma0_sq, 1.0)
        for _ in range(2):
            num_m = np.bincount(m, weights=w_eff * b_obs * (y_adj - b_obs * delta[it]), minlength=n_m)
            theta = num_m / m_den
            num_i = np.bincount(it, weights=w_eff * b_obs * (y_adj - b_obs * theta[m]), minlength=n_i)
            delta = num_i / i_den
            # Center delta
            i_w_eff = np.bincount(it, weights=wb2, minlength=n_i)
            delta -= (i_w_eff * delta).sum() / max(i_w_eff.sum(), 1e-6)

        z = theta[m] + delta[it]

        # Update (alpha_u, beta_u) per user via 2x2 ridge regression with prior beta_u ~ N(1, tau_beta^2)
        # Minimize sum_{u} (w / sigma_u^2) * (y - alpha_u - beta_u * z)^2 + (beta_u - 1)^2 / tau_beta^2 + 1e-3 * alpha_u^2
        # Equivalently multiply by sigma_u^2: sum w * (y - alpha_u - beta_u * z)^2 + sigma_u^2 * prior_beta_prec * (beta_u - 1)^2
        s00 = u_w_raw + 1e-3
        s01 = np.bincount(u, weights=w * z, minlength=n_u)
        s11 = np.bincount(u, weights=w * z * z, minlength=n_u) + sigma_u_sq * prior_beta_prec
        r0 = np.bincount(u, weights=w * y, minlength=n_u)
        r1 = np.bincount(u, weights=w * z * y, minlength=n_u) + sigma_u_sq * prior_beta_prec

        det = s00 * s11 - s01 * s01
        det = np.maximum(det, 1e-8)
        alpha = (s11 * r0 - s01 * r1) / det
        beta = (s00 * r1 - s01 * r0) / det
        beta = np.clip(beta, 0.0, 3.0)

        # Re-normalize so observation-weighted mean(beta) = 1 and mean(alpha) = 0
        mean_beta = (u_w_raw * beta).sum() / tot_w
        if mean_beta > 1e-3:
            beta /= mean_beta
            theta *= mean_beta
            delta *= mean_beta
        mean_alpha = (u_w_raw * alpha).sum() / tot_w
        alpha -= mean_alpha
        theta += mean_alpha

        # Update sigma_u^2 with Empirical Bayes shrinkage
        res = y - alpha[u] - beta[u] * (theta[m] + delta[it])
        ssr_u = np.bincount(u, weights=w * res * res, minlength=n_u)
        sigma0_sq = max(float((w * res * res).sum() / tot_w), 10.0)
        sigma_u_sq = (ssr_u + nu0 * sigma0_sq) / (u_w_raw + nu0)

    theta_out = np.where(m_w_raw > 0, theta, np.nan)
    if not return_cal:
        return theta_out
    user_rel = (beta ** 2) / sigma_u_sq
    return theta_out, {
        "type": "affine_ds",
        "alpha": alpha,
        "beta": beta,
        "sigma_sq": sigma_u_sq,
        "user_rel": user_rel,
        "kept_users": np.ones(n_u, dtype=bool),
    }


def fit_m5_crowd_bt(d, aux, w_scr, return_cal=False, alpha_prior=8.0, beta_prior=2.0, l2=0.1, n_iter=10):
    """Fast Contrastive Crowd-BT EM on within-screen pairs (ties split 0.5/0.5)."""
    n_m = aux["n_m"]
    n_u = aux["n_u"]

    win_m = aux["bt_win_m"]
    los_m = aux["bt_los_m"]
    win_u = aux["bt_win_u"]
    win_w = w_scr[aux["bt_win_s"]]
    d_wm = aux["bt_d_wm"]
    d_lm = aux["bt_d_lm"]
    inv_d = aux["bt_inv_d"]
    n_d = len(d_wm)

    t_ma = aux["bt_t_ma"]
    t_mb = aux["bt_t_mb"]
    n_t = len(t_ma)
    tie_u_w = np.bincount(aux["bt_inv_t"], weights=w_scr[aux["bt_tie_s"]], minlength=n_t) if n_t > 0 else np.array([], dtype=np.float64)

    # Active models
    m_w = np.bincount(d["obs_model"], weights=w_scr[d["obs_screen"]], minlength=n_m)
    m_seen = m_w > 0
    if not np.any(m_seen):
        theta = np.full(n_m, np.nan)
        return (theta, {"type": "ordinal"}) if return_cal else theta

    theta = np.zeros(n_m, dtype=np.float64)
    eta = np.full(n_u, alpha_prior / (alpha_prior + beta_prior), dtype=np.float64)
    u_tot_strict = np.bincount(win_u, weights=win_w, minlength=n_u)

    for _ in range(n_iter):
        if n_d > 0:
            p_win = scipy.special.expit(theta[win_m] - theta[los_m])
            e_u = eta[win_u]
            num = e_u * p_win
            den = num + (1.0 - e_u) * (1.0 - p_win)
            q = num / np.maximum(den, 1e-12)

            u_q_sum = np.bincount(win_u, weights=win_w * q, minlength=n_u)
            eta = (u_q_sum + alpha_prior) / (u_tot_strict + alpha_prior + beta_prior)

            w_fwd = np.bincount(inv_d, weights=win_w * q, minlength=n_d)
            w_rev = np.bincount(inv_d, weights=win_w * (1.0 - q), minlength=n_d)
        else:
            w_fwd = np.array([], dtype=np.float64)
            w_rev = np.array([], dtype=np.float64)

        def nll_and_grad(th):
            loss = 0.5 * l2 * np.dot(th, th)
            grad = l2 * th.copy()
            if n_d > 0:
                diff = th[d_wm] - th[d_lm]
                loss += np.dot(w_fwd, np.logaddexp(0.0, -diff)) + np.dot(w_rev, np.logaddexp(0.0, diff))
                p = scipy.special.expit(diff)
                g_pair = w_fwd * (p - 1.0) + w_rev * p
                np.add.at(grad, d_wm, g_pair)
                np.add.at(grad, d_lm, -g_pair)
            if n_t > 0:
                tdiff = th[t_ma] - th[t_mb]
                loss += 0.5 * np.dot(tie_u_w, np.logaddexp(0.0, -tdiff) + np.logaddexp(0.0, tdiff))
                tp = scipy.special.expit(tdiff)
                tg = tie_u_w * (tp - 0.5)
                np.add.at(grad, t_ma, tg)
                np.add.at(grad, t_mb, -tg)
            return loss, grad

        res = scipy.optimize.minimize(nll_and_grad, theta, jac=True, method="L-BFGS-B", options={"maxiter": 15, "ftol": 1e-7})
        theta = res.x
        theta -= theta[m_seen].mean()

    theta_out = np.where(m_seen, theta, np.nan)
    if not return_cal:
        return theta_out
    return theta_out, {"type": "ordinal", "eta": eta, "kept_users": np.ones(n_u, dtype=bool)}


CORE_METHODS = {
    "M0_unfiltered": fit_m0_unfiltered,
    "M1_baseline_02a": fit_m1_baseline_02a,
    "M2_naive_zscore": fit_m2_naive_zscore,
    "M3_additive_re": fit_m3_additive_re,
    "M4_dawid_skene_em": fit_m4_dawid_skene_em,
    "M5_crowd_bt": fit_m5_crowd_bt,
}


# =============================================================================
# Phase 3: Advanced Rectification Methods (Round 2)
# =============================================================================

def _screen_center(y_obs, d, aux):
    """Subtract unweighted screen mean from each observation."""
    n_s = aux["n_s"]
    sc = d["obs_screen"]
    sc_sum = np.bincount(sc, weights=y_obs, minlength=n_s)
    sc_mean = sc_sum / np.maximum(d["scr_len"], 1)
    return y_obs - sc_mean[sc]


def _solve_screen_laplacian(y_c, d, aux, w_scr_L, w_scr_rhs, lam=1e-3, y_anchor=None, w_scr_raw=None):
    """Exact closed-form M x M Laplacian solve for within-screen contrastive regression."""
    n_m = aux["n_m"]
    obs_m = d["obs_model"]
    obs_s = d["obs_screen"]
    k_scr = d["scr_len"].astype(np.float64)
    inv_k = 1.0 / np.maximum(k_scr, 1.0)

    L = np.zeros((n_m, n_m), dtype=np.float64)
    # Diagonal: sum w_scr_L[s] * (1 - 1/k_s)
    diag_w = w_scr_L[obs_s] * (1.0 - inv_k[obs_s])
    diag = np.bincount(obs_m, weights=diag_w, minlength=n_m)
    np.fill_diagonal(L, diag + lam)

    # Off-diagonal: -w_scr_L[s] / k_s for each unordered pair (a, b) on screen s
    p_s = aux["pair_s"]
    p_w = w_scr_L[p_s] * inv_k[p_s]
    p_ma = obs_m[aux["pair_a"]]
    p_mb = obs_m[aux["pair_b"]]
    np.add.at(L, (p_ma, p_mb), -p_w)
    np.add.at(L, (p_mb, p_ma), -p_w)

    # RHS
    rhs = np.bincount(obs_m, weights=w_scr_rhs[obs_s] * y_c, minlength=n_m)

    # Active models (nonzero diagonal weight)
    active = diag > 1e-12
    theta = np.full(n_m, np.nan, dtype=np.float64)
    if np.sum(active) < 2:
        return theta
    sub_L = L[np.ix_(active, active)]
    sub_rhs = rhs[active]
    sol = np.linalg.solve(sub_L, sub_rhs)
    sol -= sol.mean()
    if y_anchor is not None and w_scr_raw is not None:
        w_obs_raw = w_scr_raw[obs_s]
        tot = max(w_obs_raw.sum(), 1.0)
        sol += float((w_obs_raw * y_anchor).sum() / tot)
    theta[active] = sol
    return theta


def _fit_contrastive_em_core(y_obs, d, aux, w_scr, return_cal=False,
                             student_nu=None, tau_beta=0.5, nu0=10.0, n_iter=15,
                             lam=1e-2, scr_prior_w=None, y_raw_for_cal=None):
    """Within-screen heteroscedastic Dawid-Skene EM (optional Student-t & timing weights)."""
    n_m, n_u, n_s = aux["n_m"], aux["n_u"], aux["n_s"]
    obs_m = d["obs_model"]
    obs_s = d["obs_screen"]
    obs_u = d["obs_user"]
    scr_u = d["scr_user"]
    k_scr = d["scr_len"].astype(np.float64)
    dof_scr = np.maximum(k_scr - 1.0, 1.0)

    w_base = w_scr if scr_prior_w is None else (w_scr * scr_prior_w)
    y_c = _screen_center(y_obs, d, aux)

    # Initial theta from unweighted screen FE
    theta = _solve_screen_laplacian(y_c, d, aux, w_base, w_base, lam=lam)
    theta = np.nan_to_num(theta, nan=0.0)
    beta = np.ones(n_u, dtype=np.float64)

    th_c = _screen_center(theta[obs_m], d, aux)
    w_obs_base = w_base[obs_s]
    tot_w = max(w_obs_base.sum(), 1.0)
    res0 = y_c - beta[obs_u] * th_c
    sigma0_sq = max(float((w_obs_base * res0 * res0).sum() / tot_w), 1.0)
    sigma_u_sq = np.full(n_u, sigma0_sq, dtype=np.float64)
    v_scr = np.ones(n_s, dtype=np.float64)

    prior_beta_prec = 1.0 / (tau_beta ** 2)
    u_w_base = np.bincount(obs_u, weights=w_obs_base, minlength=n_u)

    for _ in range(n_iter):
        # E-step: Student-t screen outlier weights (if enabled)
        if student_nu is not None:
            res = y_c - beta[obs_u] * th_c
            ss_scr = np.bincount(obs_s, weights=res * res, minlength=n_s)
            v_scr = (student_nu + dof_scr) / (student_nu + ss_scr / np.maximum(sigma_u_sq[scr_u], 1e-6))

        # M-step for theta via exact M x M Laplacian
        w_scr_eff = w_base * v_scr / np.maximum(sigma_u_sq[scr_u], 1e-6)
        b_scr = beta[scr_u]
        theta_new = _solve_screen_laplacian(y_c, d, aux, w_scr_eff * (b_scr ** 2), w_scr_eff * b_scr, lam=lam)
        active_m = ~np.isnan(theta_new)
        if not np.any(active_m):
            break
        theta = np.nan_to_num(theta_new, nan=0.0)
        th_c = _screen_center(theta[obs_m], d, aux)

        # M-step for beta_u (ridge toward 1.0, clamped >= 0)
        w_obs_v = w_base[obs_s] * v_scr[obs_s]
        s11 = np.bincount(obs_u, weights=w_obs_v * th_c * th_c, minlength=n_u) + sigma_u_sq * prior_beta_prec
        r1 = np.bincount(obs_u, weights=w_obs_v * th_c * y_c, minlength=n_u) + sigma_u_sq * prior_beta_prec
        beta = np.clip(r1 / np.maximum(s11, 1e-8), 0.0, 3.0)

        mean_beta = (u_w_base * beta).sum() / tot_w
        if mean_beta > 1e-3:
            beta /= mean_beta
            theta *= mean_beta
            th_c *= mean_beta

        # M-step for sigma_u^2 (EB shrinkage)
        res = y_c - beta[obs_u] * th_c
        ssr_u = np.bincount(obs_u, weights=w_obs_v * res * res, minlength=n_u)
        # Scale by k/(k-1) to account for 1 dof lost per screen centering
        dof_factor = np.bincount(obs_u, weights=w_obs_base * (k_scr[obs_s] - 1.0) / np.maximum(k_scr[obs_s], 1.0), minlength=n_u)
        sigma0_sq = max(float((w_obs_v * res * res).sum() / max(dof_factor.sum(), 1.0)), 1e-3)
        sigma_u_sq = (ssr_u + nu0 * sigma0_sq) / (dof_factor + nu0)

    # Anchor theta to global mean of y_obs
    m_w_raw = np.bincount(obs_m, weights=w_scr[obs_s], minlength=n_m)
    theta_out = np.where(m_w_raw > 0, theta, np.nan)
    if np.any(m_w_raw > 0):
        g_mean = float((w_scr[obs_s] * y_obs).sum() / max(w_scr[obs_s].sum(), 1.0))
        theta_out = theta_out - np.nanmean(theta_out) + g_mean

    if not return_cal:
        return theta_out

    # Estimate alpha_u on raw score scale for held-out duplicate calibration
    y_cal_src = y_obs if y_raw_for_cal is None else y_raw_for_cal
    if y_raw_for_cal is not None:
        alpha = _fit_user_shift_deconfounded(y_cal_src, theta_out, d, aux, w_scr)
        return theta_out, {
            "type": "shift",
            "alpha": alpha,
            "user_rel": (beta ** 2) / sigma_u_sq,
            "kept_users": np.ones(n_u, dtype=bool),
        }

    u_w_r = np.bincount(obs_u, weights=w_scr[obs_s], minlength=n_u)
    th_filled = np.nan_to_num(theta_out, nan=0.0)
    alpha = np.bincount(obs_u, weights=w_scr[obs_s] * (y_obs - beta[obs_u] * th_filled[obs_m]), minlength=n_u) / (u_w_r + 1.0)
    return theta_out, {
        "type": "affine_ds",
        "alpha": alpha,
        "beta": beta,
        "sigma_sq": sigma_u_sq,
        "user_rel": (beta ** 2) / sigma_u_sq,
        "kept_users": np.ones(n_u, dtype=bool),
    }


def fit_c1_screen_fe(d, aux, w_scr, return_cal=False):
    y_c = _screen_center(d["obs_score"], d, aux)
    theta = _solve_screen_laplacian(y_c, d, aux, w_scr, w_scr, lam=1e-2, y_anchor=d["obs_score"], w_scr_raw=w_scr)
    if not return_cal:
        return theta
    # Estimate user shift alpha_u for duplicate calibration
    u = d["obs_user"]
    w_o = w_scr[d["obs_screen"]]
    u_w = np.bincount(u, weights=w_o, minlength=aux["n_u"])
    th_f = np.nan_to_num(theta, nan=0.0)
    alpha = np.bincount(u, weights=w_o * (d["obs_score"] - th_f[d["obs_model"]]), minlength=aux["n_u"]) / (u_w + 1.0)
    return theta, {"type": "shift", "alpha": alpha, "kept_users": np.ones(aux["n_u"], dtype=bool)}


def fit_c2_contrastive_ds_em(d, aux, w_scr, return_cal=False):
    return _fit_contrastive_em_core(d["obs_score"], d, aux, w_scr, return_cal=return_cal, student_nu=None)


def fit_r1_student_t_contrast_em(d, aux, w_scr, return_cal=False, nu=4.0):
    return _fit_contrastive_em_core(d["obs_score"], d, aux, w_scr, return_cal=return_cal, student_nu=nu)


def fit_r2_huber_screen_fe(d, aux, w_scr, return_cal=False, n_iter=10):
    n_s = aux["n_s"]
    obs_m = d["obs_model"]
    obs_s = d["obs_screen"]
    y_c = _screen_center(d["obs_score"], d, aux)
    v_scr = np.ones(n_s, dtype=np.float64)
    theta = _solve_screen_laplacian(y_c, d, aux, w_scr, w_scr, lam=1e-2, y_anchor=d["obs_score"], w_scr_raw=w_scr)
    for _ in range(n_iter):
        th_f = np.nan_to_num(theta, nan=0.0)
        res = y_c - _screen_center(th_f[obs_m], d, aux)
        scr_rms = np.sqrt(np.bincount(obs_s, weights=res * res, minlength=n_s) / np.maximum(d["scr_len"] - 1.0, 1.0))
        active_s = w_scr > 0
        mad = float(np.median(scr_rms[active_s])) * 1.4826 if np.any(active_s) else 10.0
        delta = max(1.345 * mad, 3.0)
        v_scr = np.where(scr_rms > delta, delta / np.maximum(scr_rms, 1e-6), 1.0)
        theta = _solve_screen_laplacian(y_c, d, aux, w_scr * v_scr, w_scr * v_scr, lam=1e-2, y_anchor=d["obs_score"], w_scr_raw=w_scr)
    if not return_cal:
        return theta
    u = d["obs_user"]
    w_o = w_scr[obs_s]
    u_w = np.bincount(u, weights=w_o, minlength=aux["n_u"])
    th_f = np.nan_to_num(theta, nan=0.0)
    alpha = np.bincount(u, weights=w_o * (d["obs_score"] - th_f[obs_m]), minlength=aux["n_u"]) / (u_w + 1.0)
    return theta, {"type": "shift", "alpha": alpha, "kept_users": np.ones(aux["n_u"], dtype=bool)}


def _rescale_to_score_std(y_tr, y_raw):
    s_raw = max(float(np.std(y_raw)), 1.0)
    s_tr = max(float(np.std(y_tr)), 1e-6)
    return (y_tr - float(np.mean(y_tr))) * (s_raw / s_tr) + float(np.mean(y_raw))


def fit_s1_loghead_contrast_em(d, aux, w_scr, return_cal=False, c=10.0, student_nu=None):
    y_raw = d["obs_score"]
    y_tr = _rescale_to_score_std(-np.log(100.0 + c - np.clip(y_raw, 0.0, 100.0)), y_raw)
    return _fit_contrastive_em_core(y_tr, d, aux, w_scr, return_cal=return_cal, student_nu=student_nu, y_raw_for_cal=y_raw)


def fit_s2_logit_contrast_em(d, aux, w_scr, return_cal=False, c=5.0, student_nu=None):
    y_raw = d["obs_score"]
    p = (np.clip(y_raw, 0.0, 100.0) + c) / (100.0 + 2.0 * c)
    y_tr = _rescale_to_score_std(np.log(p / (1.0 - p)), y_raw)
    return _fit_contrastive_em_core(y_tr, d, aux, w_scr, return_cal=return_cal, student_nu=student_nu, y_raw_for_cal=y_raw)


def fit_s3_rank_contrast_em(d, aux, w_scr, return_cal=False, student_nu=None):
    y_raw = d["obs_score"]
    ranks = scipy.stats.rankdata(y_raw, method="average")
    u_q = (ranks - 0.375) / (len(y_raw) + 0.25)
    y_tr = _rescale_to_score_std(scipy.stats.norm.ppf(u_q), y_raw)
    return _fit_contrastive_em_core(y_tr, d, aux, w_scr, return_cal=return_cal, student_nu=student_nu, y_raw_for_cal=y_raw)


def fit_e1_span_fusion_c2(d, aux, w_scr, return_cal=False, w_min=1.5, w_maj=8.0, student_nu=None):
    y_raw = d["obs_score"]
    y_fused = y_raw - w_min * d["obs_minor"] - w_maj * d["obs_major"]
    return _fit_contrastive_em_core(y_fused, d, aux, w_scr, return_cal=return_cal, student_nu=student_nu, y_raw_for_cal=y_raw)


def fit_e2_bivariate_contrast_em(d, aux, w_scr, return_cal=False, student_nu=None, tau_beta=0.5, nu0=10.0, n_iter=15, lam=1e-2):
    """Bivariate Contrastive Dawid-Skene EM: joint latent theta from BOTH cESA score & error-span channels."""
    n_m, n_u, n_s = aux["n_m"], aux["n_u"], aux["n_s"]
    obs_m = d["obs_model"]
    obs_s = d["obs_screen"]
    obs_u = d["obs_user"]
    scr_u = d["scr_user"]
    k_scr = d["scr_len"].astype(np.float64)
    dof_scr = np.maximum(k_scr - 1.0, 1.0)
    w_obs_base = w_scr[obs_s]
    tot_w = max(w_obs_base.sum(), 1.0)
    u_w_base = np.bincount(obs_u, weights=w_obs_base, minlength=n_u)
    dof_u = np.bincount(obs_u, weights=w_obs_base * (k_scr[obs_s] - 1.0) / np.maximum(k_scr[obs_s], 1.0), minlength=n_u)

    # Channel 1: cESA score; Channel 2: log-MQM span score rescaled to same std as Channel 1
    y1 = d["obs_score"]
    sp_raw = -np.log1p(1.5 * d["obs_minor"].astype(np.float64) + 8.0 * d["obs_major"].astype(np.float64))
    y2 = _rescale_to_score_std(sp_raw, y1) if np.std(sp_raw) > 1e-6 else np.zeros_like(y1)

    y1_c = _screen_center(y1, d, aux)
    y2_c = _screen_center(y2, d, aux)

    theta = _solve_screen_laplacian(y1_c, d, aux, w_scr, w_scr, lam=lam)
    theta = np.nan_to_num(theta, nan=0.0)
    th_c = _screen_center(theta[obs_m], d, aux)

    b1 = np.ones(n_u, dtype=np.float64)
    b2 = np.ones(n_u, dtype=np.float64)
    s1_sq = np.full(n_u, max(float((w_obs_base * (y1_c - th_c) ** 2).sum() / tot_w), 1.0))
    s2_sq = np.full(n_u, max(float((w_obs_base * (y2_c - th_c) ** 2).sum() / tot_w), 1.0))
    v1_scr = np.ones(n_s, dtype=np.float64)
    v2_scr = np.ones(n_s, dtype=np.float64)
    prior_prec = 1.0 / (tau_beta ** 2)

    for _ in range(n_iter):
        if student_nu is not None:
            r1 = y1_c - b1[obs_u] * th_c
            r2 = y2_c - b2[obs_u] * th_c
            ss1 = np.bincount(obs_s, weights=r1 * r1, minlength=n_s)
            ss2 = np.bincount(obs_s, weights=r2 * r2, minlength=n_s)
            v1_scr = (student_nu + dof_scr) / (student_nu + ss1 / np.maximum(s1_sq[scr_u], 1e-6))
            v2_scr = (student_nu + dof_scr) / (student_nu + ss2 / np.maximum(s2_sq[scr_u], 1e-6))

        # Combine both channels in a single M x M Laplacian!
        # Effective per-screen weight for L = w1*b1^2 + w2*b2^2
        # Effective RHS = w1*b1*y1_c + w2*b2*y2_c
        w1_s = w_scr * v1_scr / np.maximum(s1_sq[scr_u], 1e-6)
        w2_s = w_scr * v2_scr / np.maximum(s2_sq[scr_u], 1e-6)
        b1_s = b1[scr_u]
        b2_s = b2[scr_u]

        w_L = w1_s * (b1_s ** 2) + w2_s * (b2_s ** 2)
        y_comb_rhs_obs = (w1_s[obs_s] * b1[obs_u] * y1_c + w2_s[obs_s] * b2[obs_u] * y2_c)
        # Solve with w_scr_rhs = 1 and pre-multiplied rhs
        theta_new = _solve_screen_laplacian(y_comb_rhs_obs, d, aux, w_L, np.ones(n_s, dtype=np.float64), lam=lam)
        if np.all(np.isnan(theta_new)):
            break
        theta = np.nan_to_num(theta_new, nan=0.0)
        th_c = _screen_center(theta[obs_m], d, aux)

        # Update channel 1 (b1, s1_sq)
        w1_o = w_scr[obs_s] * v1_scr[obs_s]
        b1 = np.clip(
            (np.bincount(obs_u, weights=w1_o * th_c * y1_c, minlength=n_u) + s1_sq * prior_prec)
            / np.maximum(np.bincount(obs_u, weights=w1_o * th_c * th_c, minlength=n_u) + s1_sq * prior_prec, 1e-8),
            0.0, 3.0
        )
        # Anchor scale on channel 1 (score scale)
        mb1 = (u_w_base * b1).sum() / tot_w
        if mb1 > 1e-3:
            b1 /= mb1
            theta *= mb1
            th_c *= mb1

        # Update channel 2 (b2, s2_sq) — prior centered at 0 so users with no spans shrink cleanly to 0!
        w2_o = w_scr[obs_s] * v2_scr[obs_s]
        b2 = np.clip(
            np.bincount(obs_u, weights=w2_o * th_c * y2_c, minlength=n_u)
            / np.maximum(np.bincount(obs_u, weights=w2_o * th_c * th_c, minlength=n_u) + s2_sq * prior_prec, 1e-8),
            0.0, 3.0
        )

        r1 = y1_c - b1[obs_u] * th_c
        r2 = y2_c - b2[obs_u] * th_c
        ssr1 = np.bincount(obs_u, weights=w1_o * r1 * r1, minlength=n_u)
        ssr2 = np.bincount(obs_u, weights=w2_o * r2 * r2, minlength=n_u)
        s1_0 = max(float((w1_o * r1 * r1).sum() / max(dof_u.sum(), 1.0)), 1e-3)
        s2_0 = max(float((w2_o * r2 * r2).sum() / max(dof_u.sum(), 1.0)), 1e-3)
        s1_sq = (ssr1 + nu0 * s1_0) / (dof_u + nu0)
        s2_sq = (ssr2 + nu0 * s2_0) / (dof_u + nu0)

    m_w_raw = np.bincount(obs_m, weights=w_obs_base, minlength=n_m)
    theta_out = np.where(m_w_raw > 0, theta, np.nan)
    if np.any(m_w_raw > 0):
        g_mean = float((w_obs_base * y1).sum() / tot_w)
        theta_out = theta_out - np.nanmean(theta_out) + g_mean

    if not return_cal:
        return theta_out
    th_f = np.nan_to_num(theta_out, nan=0.0)
    alpha = np.bincount(obs_u, weights=w_obs_base * (y1 - b1[obs_u] * th_f[obs_m]), minlength=n_u) / (u_w_base + 1.0)
    return theta_out, {
        "type": "affine_ds",
        "alpha": alpha,
        "beta": b1,
        "sigma_sq": s1_sq,
        "user_rel": (b1 ** 2) / s1_sq + (b2 ** 2) / s2_sq,
        "kept_users": np.ones(n_u, dtype=bool),
    }


def fit_t1_timing_filter_c2(d, aux, w_scr, return_cal=False, min_sec=5.0):
    sec = d["scr_sec"]
    # Keep screens with missing timing or sec >= min_sec
    keep_s = np.isnan(sec) | (sec >= min_sec)
    w_f = np.where(keep_s, w_scr, 0.0)
    if w_f.sum() < 10:
        w_f = w_scr
    return _fit_contrastive_em_core(d["obs_score"], d, aux, w_f, return_cal=return_cal, student_nu=None)


def fit_t2_timing_weight_c2(d, aux, w_scr, return_cal=False, sat_sec=8.0):
    sec = d["scr_sec"]
    tw = np.where(np.isnan(sec), 1.0, np.clip(sec / sat_sec, 0.1, 1.0)).astype(np.float64)
    return _fit_contrastive_em_core(d["obs_score"], d, aux, w_scr, return_cal=return_cal, student_nu=None, scr_prior_w=tw)


def fit_o1_davidson_crowd_bt(d, aux, w_scr, return_cal=False, alpha_prior=8.0, beta_prior=2.0, l2=0.1, n_iter=10):
    """Tie-aware Davidson Crowd-BT EM: explicit tie parameter log_nu fitted jointly with theta."""
    n_m = aux["n_m"]
    n_u = aux["n_u"]

    win_m = aux["bt_win_m"]
    los_m = aux["bt_los_m"]
    win_u = aux["bt_win_u"]
    win_w = w_scr[aux["bt_win_s"]]
    d_wm = aux["bt_d_wm"]
    d_lm = aux["bt_d_lm"]
    inv_d = aux["bt_inv_d"]
    n_d = len(d_wm)

    t_ma = aux["bt_t_ma"]
    t_mb = aux["bt_t_mb"]
    n_t = len(t_ma)
    tie_u_w = np.bincount(aux["bt_inv_t"], weights=w_scr[aux["bt_tie_s"]], minlength=n_t) if n_t > 0 else np.array([], dtype=np.float64)

    m_w = np.bincount(d["obs_model"], weights=w_scr[d["obs_screen"]], minlength=n_m)
    m_seen = m_w > 0
    if not np.any(m_seen):
        theta = np.full(n_m, np.nan)
        return (theta, {"type": "ordinal"}) if return_cal else theta

    theta = np.zeros(n_m, dtype=np.float64)
    log_nu = 0.0  # nu = exp(log_nu)
    eta = np.full(n_u, alpha_prior / (alpha_prior + beta_prior), dtype=np.float64)
    u_tot_strict = np.bincount(win_u, weights=win_w, minlength=n_u)

    for _ in range(n_iter):
        if n_d > 0:
            # Conditional on non-tie, Davidson win prob is exp(theta_a) / (exp(theta_a) + exp(theta_b)) = sigmoid(theta_a - theta_b)!
            p_win = scipy.special.expit(theta[win_m] - theta[los_m])
            e_u = eta[win_u]
            num = e_u * p_win
            den = num + (1.0 - e_u) * (1.0 - p_win)
            q = num / np.maximum(den, 1e-12)
            u_q_sum = np.bincount(win_u, weights=win_w * q, minlength=n_u)
            eta = (u_q_sum + alpha_prior) / (u_tot_strict + alpha_prior + beta_prior)
            w_fwd = np.bincount(inv_d, weights=win_w * q, minlength=n_d)
            w_rev = np.bincount(inv_d, weights=win_w * (1.0 - q), minlength=n_d)
        else:
            w_fwd = np.array([], dtype=np.float64)
            w_rev = np.array([], dtype=np.float64)

        x0 = np.append(theta, log_nu)

        def nll_and_grad(x):
            th = x[:-1]
            lnu = float(np.clip(x[-1], -4.0, 4.0))
            nu = math.exp(lnu)
            loss = 0.5 * l2 * np.dot(th, th) + 0.05 * lnu * lnu
            grad = np.zeros_like(x)
            grad[:-1] = l2 * th
            grad[-1] = 0.1 * lnu

            if n_d > 0:
                # For pair (a, b): Z = e^ta + e^tb + nu * e^((ta+tb)/2)
                # Divide by e^((ta+tb)/2): Z' = e^(d/2) + e^(-d/2) + nu = 2 cosh(d/2) + nu
                d_val = np.clip(th[d_wm] - th[d_lm], -20.0, 20.0)
                hd = 0.5 * d_val
                eh = np.exp(hd)
                emh = np.exp(-hd)
                Z = eh + emh + nu
                logZ = np.log(Z)
                w_sum = w_fwd + w_rev
                # -log P(a>b) = logZ - d/2; -log P(b>a) = logZ + d/2
                loss += np.dot(w_sum, logZ) - 0.5 * np.dot(w_fwd - w_rev, d_val)
                dlogZ_dd = 0.5 * (eh - emh) / Z
                g_d = w_sum * dlogZ_dd - 0.5 * (w_fwd - w_rev)
                np.add.at(grad[:-1], d_wm, g_d)
                np.add.at(grad[:-1], d_lm, -g_d)
                grad[-1] += np.dot(w_sum, nu / Z)

            if n_t > 0:
                d_val = np.clip(th[t_ma] - th[t_mb], -20.0, 20.0)
                hd = 0.5 * d_val
                eh = np.exp(hd)
                emh = np.exp(-hd)
                Z = eh + emh + nu
                # -log P(tie) = logZ - lnu
                loss += np.dot(tie_u_w, np.log(Z) - lnu)
                dlogZ_dd = 0.5 * (eh - emh) / Z
                g_d = tie_u_w * dlogZ_dd
                np.add.at(grad[:-1], t_ma, g_d)
                np.add.at(grad[:-1], t_mb, -g_d)
                grad[-1] += np.dot(tie_u_w, nu / Z - 1.0)

            return loss, grad

        res = scipy.optimize.minimize(nll_and_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 15, "ftol": 1e-7})
        theta = res.x[:-1]
        log_nu = float(np.clip(res.x[-1], -4.0, 4.0))
        theta -= theta[m_seen].mean()

    theta_out = np.where(m_seen, theta, np.nan)
    if not return_cal:
        return theta_out
    return theta_out, {"type": "ordinal", "eta": eta, "nu": math.exp(log_nu), "kept_users": np.ones(n_u, dtype=bool)}


def fit_o2_cardinal_bt(d, aux, w_scr, return_cal=False, scale=25.0, n_iter=12, nu0=10.0, lam=1e-2):
    """Bounded pairwise cardinal contrast model: tanh((y_a - y_b)/scale) weighted by annotator precision."""
    n_m, n_u = aux["n_m"], aux["n_u"]
    pa, pb, ps, pu = aux["pair_a"], aux["pair_b"], aux["pair_s"], aux["pair_u"]
    pw = w_scr[ps]
    obs_m = d["obs_model"]
    obs_y = d["obs_score"]
    ma, mb = obs_m[pa], obs_m[pb]
    y_diff = np.tanh((obs_y[pa] - obs_y[pb]) / scale)

    # Solve weighted pairwise Laplacian: min sum w_p * (y_diff_p - (theta_a - theta_b))^2
    u_w = np.bincount(pu, weights=pw, minlength=n_u)
    tot_w = max(pw.sum(), 1.0)
    sigma_u_sq = np.ones(n_u, dtype=np.float64)
    theta = np.zeros(n_m, dtype=np.float64)

    for _ in range(n_iter):
        w_eff = pw / np.maximum(sigma_u_sq[pu], 1e-4)
        L = np.zeros((n_m, n_m), dtype=np.float64)
        rhs = np.zeros(n_m, dtype=np.float64)
        np.add.at(L, (ma, ma), w_eff)
        np.add.at(L, (mb, mb), w_eff)
        np.add.at(L, (ma, mb), -w_eff)
        np.add.at(L, (mb, ma), -w_eff)
        np.add.at(rhs, ma, w_eff * y_diff)
        np.add.at(rhs, mb, -w_eff * y_diff)
        diag = np.diag(L)
        active = diag > 1e-12
        if np.sum(active) < 2:
            break
        sub_L = L[np.ix_(active, active)] + lam * np.eye(int(np.sum(active)))
        sol = np.linalg.solve(sub_L, rhs[active])
        sol -= sol.mean()
        theta[:] = 0.0
        theta[active] = sol

        res = y_diff - (theta[ma] - theta[mb])
        ssr_u = np.bincount(pu, weights=pw * res * res, minlength=n_u)
        s0 = max(float((pw * res * res).sum() / tot_w), 1e-4)
        sigma_u_sq = (ssr_u + nu0 * s0) / (u_w + nu0)

    m_w = np.bincount(obs_m, weights=w_scr[d["obs_screen"]], minlength=n_m)
    theta_out = np.where(m_w > 0, theta, np.nan)
    if not return_cal:
        return theta_out
    return theta_out, {"type": "ordinal", "kept_users": np.ones(n_u, dtype=bool)}


ROUND2_METHODS = {
    "C1_screen_fe": fit_c1_screen_fe,
    "C2_contrastive_ds_em": fit_c2_contrastive_ds_em,
    "R1_student_t_c2": fit_r1_student_t_contrast_em,
    "R2_huber_screen_fe": fit_r2_huber_screen_fe,
    "S1_loghead_c2": fit_s1_loghead_contrast_em,
    "S2_logit_c2": fit_s2_logit_contrast_em,
    "S3_rank_c2": fit_s3_rank_contrast_em,
    "E1_span_fusion_c2": fit_e1_span_fusion_c2,
    "E2_bivariate_c2": fit_e2_bivariate_contrast_em,
    "T1_timing_filter_c2": fit_t1_timing_filter_c2,
    "T2_timing_weight_c2": fit_t2_timing_weight_c2,
    "O1_davidson_cbt": fit_o1_davidson_crowd_bt,
    "O2_cardinal_bt": fit_o2_cardinal_bt,
}


# =============================================================================
# Phase 3 (Round 3): Synthesis & Combination of Orthogonal Winners
# =============================================================================

def _blom_transform(y_raw):
    ranks = scipy.stats.rankdata(y_raw, method="average")
    u_q = (ranks - 0.375) / (len(y_raw) + 0.25)
    return _rescale_to_score_std(scipy.stats.norm.ppf(u_q), y_raw)


def _timing_weights(d, sat_sec=8.0):
    sec = d["scr_sec"]
    return np.where(np.isnan(sec), 1.0, np.clip(sec / sat_sec, 0.1, 1.0)).astype(np.float64)


def fit_f1_rank_huber_fe(d, aux, w_scr, return_cal=False, n_iter=10):
    """Normal-score (Blom) + Huber-weighted within-screen FE (ultra-simple, high power)."""
    y_raw = d["obs_score"]
    y_tr = _blom_transform(y_raw)
    n_s = aux["n_s"]
    obs_m = d["obs_model"]
    obs_s = d["obs_screen"]
    y_c = _screen_center(y_tr, d, aux)
    v_scr = np.ones(n_s, dtype=np.float64)
    theta = _solve_screen_laplacian(y_c, d, aux, w_scr, w_scr, lam=1e-2, y_anchor=y_tr, w_scr_raw=w_scr)
    for _ in range(n_iter):
        th_f = np.nan_to_num(theta, nan=0.0)
        res = y_c - _screen_center(th_f[obs_m], d, aux)
        scr_rms = np.sqrt(np.bincount(obs_s, weights=res * res, minlength=n_s) / np.maximum(d["scr_len"] - 1.0, 1.0))
        active_s = w_scr > 0
        mad = float(np.median(scr_rms[active_s])) * 1.4826 if np.any(active_s) else 10.0
        delta = max(1.345 * mad, 3.0)
        v_scr = np.where(scr_rms > delta, delta / np.maximum(scr_rms, 1e-6), 1.0)
        theta = _solve_screen_laplacian(y_c, d, aux, w_scr * v_scr, w_scr * v_scr, lam=1e-2, y_anchor=y_tr, w_scr_raw=w_scr)
    if not return_cal:
        return theta
    u = d["obs_user"]
    w_o = w_scr[obs_s]
    u_w = np.bincount(u, weights=w_o, minlength=aux["n_u"])
    th_f = np.nan_to_num(theta, nan=0.0)
    alpha = np.bincount(u, weights=w_o * (y_raw - th_f[obs_m]), minlength=aux["n_u"]) / (u_w + 1.0)
    return theta, {"type": "shift", "alpha": alpha, "kept_users": np.ones(aux["n_u"], dtype=bool)}


def fit_f2_rank_studt_c2(d, aux, w_scr, return_cal=False, nu=4.0):
    """Normal-score (Blom) + Student-t Contrastive Dawid-Skene EM."""
    y_raw = d["obs_score"]
    y_tr = _blom_transform(y_raw)
    return _fit_contrastive_em_core(y_tr, d, aux, w_scr, return_cal=return_cal, student_nu=nu, y_raw_for_cal=y_raw)


def _fit_bivariate_contrast_core(d, aux, w_scr, return_cal=False,
                                 use_rank=True, student_nu=4.0, use_timing=False,
                                 fit_beta=True, tau_beta=0.5, nu0=10.0, n_iter=15, lam=1e-2):
    """Flexible Bivariate Contrastive EM (Score + Log-MQM Spans) with optional Blom rank, Student-t, timing, and beta."""
    n_m, n_u, n_s = aux["n_m"], aux["n_u"], aux["n_s"]
    obs_m = d["obs_model"]
    obs_s = d["obs_screen"]
    obs_u = d["obs_user"]
    scr_u = d["scr_user"]
    k_scr = d["scr_len"].astype(np.float64)
    dof_scr = np.maximum(k_scr - 1.0, 1.0)

    w_base = w_scr * _timing_weights(d) if use_timing else w_scr
    w_obs_base = w_base[obs_s]
    tot_w = max(w_obs_base.sum(), 1.0)
    u_w_base = np.bincount(obs_u, weights=w_obs_base, minlength=n_u)
    dof_u = np.bincount(obs_u, weights=w_obs_base * (k_scr[obs_s] - 1.0) / np.maximum(k_scr[obs_s], 1.0), minlength=n_u)

    y_raw = d["obs_score"]
    y1 = _blom_transform(y_raw) if use_rank else y_raw
    sp_raw = -np.log1p(1.5 * d["obs_minor"].astype(np.float64) + 8.0 * d["obs_major"].astype(np.float64))
    y2 = _rescale_to_score_std(sp_raw, y1) if np.std(sp_raw) > 1e-6 else np.zeros_like(y1)

    y1_c = _screen_center(y1, d, aux)
    y2_c = _screen_center(y2, d, aux)

    theta = _solve_screen_laplacian(y1_c, d, aux, w_base, w_base, lam=lam)
    theta = np.nan_to_num(theta, nan=0.0)
    th_c = _screen_center(theta[obs_m], d, aux)

    b1 = np.ones(n_u, dtype=np.float64)
    b2 = np.ones(n_u, dtype=np.float64)
    s1_sq = np.full(n_u, max(float((w_obs_base * (y1_c - th_c) ** 2).sum() / tot_w), 1.0))
    s2_sq = np.full(n_u, max(float((w_obs_base * (y2_c - th_c) ** 2).sum() / tot_w), 1.0))
    v1_scr = np.ones(n_s, dtype=np.float64)
    v2_scr = np.ones(n_s, dtype=np.float64)
    prior_prec = 1.0 / (tau_beta ** 2)

    for _ in range(n_iter):
        if student_nu is not None:
            r1 = y1_c - b1[obs_u] * th_c
            r2 = y2_c - b2[obs_u] * th_c
            ss1 = np.bincount(obs_s, weights=r1 * r1, minlength=n_s)
            ss2 = np.bincount(obs_s, weights=r2 * r2, minlength=n_s)
            v1_scr = (student_nu + dof_scr) / (student_nu + ss1 / np.maximum(s1_sq[scr_u], 1e-6))
            v2_scr = (student_nu + dof_scr) / (student_nu + ss2 / np.maximum(s2_sq[scr_u], 1e-6))

        w1_s = w_base * v1_scr / np.maximum(s1_sq[scr_u], 1e-6)
        w2_s = w_base * v2_scr / np.maximum(s2_sq[scr_u], 1e-6)
        b1_s = b1[scr_u]
        b2_s = b2[scr_u]

        w_L = w1_s * (b1_s ** 2) + w2_s * (b2_s ** 2)
        y_comb_rhs_obs = w1_s[obs_s] * b1[obs_u] * y1_c + w2_s[obs_s] * b2[obs_u] * y2_c
        theta_new = _solve_screen_laplacian(y_comb_rhs_obs, d, aux, w_L, np.ones(n_s, dtype=np.float64), lam=lam)
        if np.all(np.isnan(theta_new)):
            break
        theta = np.nan_to_num(theta_new, nan=0.0)
        th_c = _screen_center(theta[obs_m], d, aux)

        w1_o = w_base[obs_s] * v1_scr[obs_s]
        w2_o = w_base[obs_s] * v2_scr[obs_s]
        if fit_beta:
            b1 = np.clip(
                (np.bincount(obs_u, weights=w1_o * th_c * y1_c, minlength=n_u) + s1_sq * prior_prec)
                / np.maximum(np.bincount(obs_u, weights=w1_o * th_c * th_c, minlength=n_u) + s1_sq * prior_prec, 1e-8),
                0.0, 3.0
            )
            mb1 = (u_w_base * b1).sum() / tot_w
            if mb1 > 1e-3:
                b1 /= mb1
                theta *= mb1
                th_c *= mb1
        # Always fit b2 (span channel slope) with 0-centered prior so spanless users get b2=0
        b2 = np.clip(
            np.bincount(obs_u, weights=w2_o * th_c * y2_c, minlength=n_u)
            / np.maximum(np.bincount(obs_u, weights=w2_o * th_c * th_c, minlength=n_u) + s2_sq * prior_prec, 1e-8),
            0.0, 3.0
        )

        r1 = y1_c - b1[obs_u] * th_c
        r2 = y2_c - b2[obs_u] * th_c
        ssr1 = np.bincount(obs_u, weights=w1_o * r1 * r1, minlength=n_u)
        ssr2 = np.bincount(obs_u, weights=w2_o * r2 * r2, minlength=n_u)
        s1_0 = max(float((w1_o * r1 * r1).sum() / max(dof_u.sum(), 1.0)), 1e-3)
        s2_0 = max(float((w2_o * r2 * r2).sum() / max(dof_u.sum(), 1.0)), 1e-3)
        s1_sq = (ssr1 + nu0 * s1_0) / (dof_u + nu0)
        s2_sq = (ssr2 + nu0 * s2_0) / (dof_u + nu0)

    m_w_raw = np.bincount(obs_m, weights=w_scr[obs_s], minlength=n_m)
    theta_out = np.where(m_w_raw > 0, theta, np.nan)
    if np.any(m_w_raw > 0):
        g_mean = float((w_scr[obs_s] * y_raw).sum() / max(w_scr[obs_s].sum(), 1.0))
        theta_out = theta_out - np.nanmean(theta_out) + g_mean

    if not return_cal:
        return theta_out
    alpha = _fit_user_shift_deconfounded(y_raw, theta_out, d, aux, w_scr)
    return theta_out, {
        "type": "shift",
        "alpha": alpha,
        "user_rel": (b1 ** 2) / s1_sq + (b2 ** 2) / s2_sq,
        "kept_users": np.ones(n_u, dtype=bool),
    }


def fit_f3_biv_rank_studt(d, aux, w_scr, return_cal=False):
    return _fit_bivariate_contrast_core(d, aux, w_scr, return_cal=return_cal, use_rank=True, student_nu=4.0, use_timing=False, fit_beta=True)


def fit_f4_biv_rank_studt_t(d, aux, w_scr, return_cal=False):
    return _fit_bivariate_contrast_core(d, aux, w_scr, return_cal=return_cal, use_rank=True, student_nu=4.0, use_timing=True, fit_beta=True)


def fit_f5_biv_rank_prec_t(d, aux, w_scr, return_cal=False):
    """Bivariate (Rank cESA + Log-MQM Spans) + Student-t + Per-User Precision (beta1=1, no beta over-shrinkage) + Timing."""
    return _fit_bivariate_contrast_core(d, aux, w_scr, return_cal=return_cal, use_rank=True, student_nu=4.0, use_timing=True, fit_beta=False)


def fit_f6_biv_cardinal_bt(d, aux, w_scr, return_cal=False, scale=20.0, n_iter=12, nu0=10.0, lam=1e-2):
    """Bivariate bounded tanh pairwise precision Laplacian (Rank cESA + Log-MQM Spans + Timing)."""
    n_m, n_u = aux["n_m"], aux["n_u"]
    pa, pb, ps, pu = aux["pair_a"], aux["pair_b"], aux["pair_s"], aux["pair_u"]
    pw = w_scr[ps] * _timing_weights(d)[ps]
    obs_m = d["obs_model"]
    ma, mb = obs_m[pa], obs_m[pb]

    y1 = _blom_transform(d["obs_score"])
    sp_raw = -np.log1p(1.5 * d["obs_minor"].astype(np.float64) + 8.0 * d["obs_major"].astype(np.float64))
    y2 = _rescale_to_score_std(sp_raw, y1) if np.std(sp_raw) > 1e-6 else np.zeros_like(y1)

    d1 = np.tanh((y1[pa] - y1[pb]) / scale)
    d2 = np.tanh((y2[pa] - y2[pb]) / scale)

    u_w = np.bincount(pu, weights=pw, minlength=n_u)
    tot_w = max(pw.sum(), 1.0)
    s1_sq = np.ones(n_u, dtype=np.float64)
    s2_sq = np.full(n_u, 2.0, dtype=np.float64)
    b2 = np.full(n_u, 0.5, dtype=np.float64)
    theta = np.zeros(n_m, dtype=np.float64)

    for _ in range(n_iter):
        w1 = pw / np.maximum(s1_sq[pu], 1e-4)
        w2 = pw / np.maximum(s2_sq[pu], 1e-4)
        b2_p = b2[pu]
        w_L = w1 + w2 * (b2_p ** 2)
        rhs_p = w1 * d1 + w2 * b2_p * d2

        L = np.zeros((n_m, n_m), dtype=np.float64)
        rhs = np.zeros(n_m, dtype=np.float64)
        np.add.at(L, (ma, ma), w_L)
        np.add.at(L, (mb, mb), w_L)
        np.add.at(L, (ma, mb), -w_L)
        np.add.at(L, (mb, ma), -w_L)
        np.add.at(rhs, ma, rhs_p)
        np.add.at(rhs, mb, -rhs_p)
        diag = np.diag(L)
        active = diag > 1e-12
        if np.sum(active) < 2:
            break
        sub_L = L[np.ix_(active, active)] + lam * np.eye(int(np.sum(active)))
        sol = np.linalg.solve(sub_L, rhs[active])
        sol -= sol.mean()
        theta[:] = 0.0
        theta[active] = sol

        td = theta[ma] - theta[mb]
        # Update b2 with 0-centered prior
        b2 = np.clip(
            np.bincount(pu, weights=pw * td * d2, minlength=n_u)
            / np.maximum(np.bincount(pu, weights=pw * td * td, minlength=n_u) + s2_sq * 4.0, 1e-8),
            0.0, 2.0
        )
        r1 = d1 - td
        r2 = d2 - b2[pu] * td
        s1_0 = max(float((pw * r1 * r1).sum() / tot_w), 1e-4)
        s2_0 = max(float((pw * r2 * r2).sum() / tot_w), 1e-4)
        s1_sq = (np.bincount(pu, weights=pw * r1 * r1, minlength=n_u) + nu0 * s1_0) / (u_w + nu0)
        s2_sq = (np.bincount(pu, weights=pw * r2 * r2, minlength=n_u) + nu0 * s2_0) / (u_w + nu0)

    m_w = np.bincount(obs_m, weights=w_scr[d["obs_screen"]], minlength=n_m)
    theta_out = np.where(m_w > 0, theta, np.nan)
    if not return_cal:
        return theta_out
    return theta_out, {"type": "ordinal", "kept_users": np.ones(n_u, dtype=bool)}


def fit_f7_rank_studt_m4(d, aux, w_scr, return_cal=False, nu=4.0, lam_i=1.0, tau_beta=0.5, nu0=10.0, n_iter=15):
    """Upgraded full-data M4 (item+user+scale+Student-t) on Blom-transformed scores (tests cross-screen gain)."""
    y_raw = d["obs_score"]
    y = _blom_transform(y_raw)
    m, u, it = d["obs_model"], d["obs_user"], d["obs_item"]
    w = w_scr[d["obs_screen"]] * _timing_weights(d)[d["obs_screen"]]
    n_m, n_u, n_i = aux["n_m"], aux["n_u"], aux["n_i"]

    m_w_raw = np.bincount(m, weights=w_scr[d["obs_screen"]], minlength=n_m)
    u_w_raw = np.bincount(u, weights=w, minlength=n_u)
    tot_w = max(w.sum(), 1.0)

    theta, alpha, delta = _solve_additive_alternating(y, m, u, it, w, n_m, n_u, n_i, lam_u=1.0, lam_i=lam_i, n_iter=12)
    theta = np.nan_to_num(theta, nan=0.0)
    beta = np.ones(n_u, dtype=np.float64)
    res0 = y - alpha[u] - beta[u] * (theta[m] + delta[it])
    sigma0_sq = max(float((w * res0 * res0).sum() / tot_w), 25.0)
    sigma_u_sq = np.full(n_u, sigma0_sq, dtype=np.float64)
    prior_beta_prec = 1.0 / (tau_beta ** 2)

    for _ in range(n_iter):
        res = y - alpha[u] - beta[u] * (theta[m] + delta[it])
        v_obs = (nu + 1.0) / (nu + (res * res) / np.maximum(sigma_u_sq[u], 1e-6))
        w_v = w * v_obs
        w_eff = w_v / np.maximum(sigma_u_sq[u], 1e-6)
        b_obs = beta[u]
        wb2 = w_eff * (b_obs ** 2)

        y_adj = y - alpha[u]
        m_den = np.bincount(m, weights=wb2, minlength=n_m) + 1e-4
        i_den = np.bincount(it, weights=wb2, minlength=n_i) + lam_i / max(sigma0_sq, 1.0)
        for _ in range(2):
            theta = np.bincount(m, weights=w_eff * b_obs * (y_adj - b_obs * delta[it]), minlength=n_m) / m_den
            delta = np.bincount(it, weights=w_eff * b_obs * (y_adj - b_obs * theta[m]), minlength=n_i) / i_den
            i_we = np.bincount(it, weights=wb2, minlength=n_i)
            delta -= (i_we * delta).sum() / max(i_we.sum(), 1e-6)

        z = theta[m] + delta[it]
        s00 = np.bincount(u, weights=w_v, minlength=n_u) + 1e-3
        s01 = np.bincount(u, weights=w_v * z, minlength=n_u)
        s11 = np.bincount(u, weights=w_v * z * z, minlength=n_u) + sigma_u_sq * prior_beta_prec
        r0 = np.bincount(u, weights=w_v * y, minlength=n_u)
        r1 = np.bincount(u, weights=w_v * z * y, minlength=n_u) + sigma_u_sq * prior_beta_prec
        det = np.maximum(s00 * s11 - s01 * s01, 1e-8)
        alpha = (s11 * r0 - s01 * r1) / det
        beta = np.clip((s00 * r1 - s01 * r0) / det, 0.0, 3.0)

        mb = (u_w_raw * beta).sum() / tot_w
        if mb > 1e-3:
            beta /= mb
            theta *= mb
            delta *= mb
        ma_ = (u_w_raw * alpha).sum() / tot_w
        alpha -= ma_
        theta += ma_

        res = y - alpha[u] - beta[u] * (theta[m] + delta[it])
        ssr_u = np.bincount(u, weights=w_v * res * res, minlength=n_u)
        sigma0_sq = max(float((w_v * res * res).sum() / tot_w), 10.0)
        sigma_u_sq = (ssr_u + nu0 * sigma0_sq) / (u_w_raw + nu0)

    theta_out = np.where(m_w_raw > 0, theta, np.nan)
    if not return_cal:
        return theta_out
    u_w_r = np.bincount(u, weights=w_scr[d["obs_screen"]], minlength=n_u)
    th_f = np.nan_to_num(theta_out, nan=0.0)
    alpha_raw = np.bincount(u, weights=w_scr[d["obs_screen"]] * (y_raw - th_f[m]), minlength=n_u) / (u_w_r + 1.0)
    return theta_out, {
        "type": "shift",
        "alpha": alpha_raw,
        "user_rel": (beta ** 2) / sigma_u_sq,
        "kept_users": np.ones(n_u, dtype=bool),
    }


ROUND3_METHODS = {
    "F1_rank_huber_fe": fit_f1_rank_huber_fe,
    "F2_rank_studt_c2": fit_f2_rank_studt_c2,
    "F3_biv_rank_studt": fit_f3_biv_rank_studt,
    "F4_biv_rank_studt_t": fit_f4_biv_rank_studt_t,
    "F5_biv_rank_prec_t": fit_f5_biv_rank_prec_t,
    "F6_biv_cardinal_bt": fit_f6_biv_cardinal_bt,
    "F7_rank_studt_m4": fit_f7_rank_studt_m4,
}


# =============================================================================
# Phase 3 (Round 3b): Targeted Ablations & Finalist Upgrades
# =============================================================================

def _fit_user_shift_deconfounded(y_raw, theta_raw_scale, d, aux, w_scr, n_iter=6):
    """Estimate user leniency alpha_u jointly with item difficulty delta_i (holding theta fixed)."""
    u, it, m = d["obs_user"], d["obs_item"], d["obs_model"]
    w = w_scr[d["obs_screen"]]
    n_u, n_i = aux["n_u"], aux["n_i"]
    u_w = np.bincount(u, weights=w, minlength=n_u)
    i_w = np.bincount(it, weights=w, minlength=n_i)
    tot_w = max(w.sum(), 1.0)
    res0 = y_raw - np.nan_to_num(theta_raw_scale, nan=0.0)[m]
    alpha = np.zeros(n_u, dtype=np.float64)
    delta = np.zeros(n_i, dtype=np.float64)
    for _ in range(n_iter):
        alpha = np.bincount(u, weights=w * (res0 - delta[it]), minlength=n_u) / (u_w + 1.0)
        alpha -= (u_w * alpha).sum() / tot_w
        delta = np.bincount(it, weights=w * (res0 - alpha[u]), minlength=n_i) / (i_w + 1.0)
        delta -= (i_w * delta).sum() / tot_w
    return alpha


def _fit_univariate_prec_core(d, aux, w_scr, return_cal=False,
                              use_rank=True, student_nu=4.0, use_timing=True,
                              nu0=10.0, n_iter=15, lam=1e-2):
    """Score-only Contrastive Student-t + Per-User Precision (beta=1) + optional Blom rank & timing."""
    n_m, n_u, n_s = aux["n_m"], aux["n_u"], aux["n_s"]
    obs_m = d["obs_model"]
    obs_s = d["obs_screen"]
    obs_u = d["obs_user"]
    scr_u = d["scr_user"]
    k_scr = d["scr_len"].astype(np.float64)
    dof_scr = np.maximum(k_scr - 1.0, 1.0)

    w_base = w_scr * _timing_weights(d) if use_timing else w_scr
    w_obs_base = w_base[obs_s]
    tot_w = max(w_obs_base.sum(), 1.0)
    dof_u = np.bincount(obs_u, weights=w_obs_base * (k_scr[obs_s] - 1.0) / np.maximum(k_scr[obs_s], 1.0), minlength=n_u)

    y_raw = d["obs_score"]
    y1 = _blom_transform(y_raw) if use_rank else y_raw
    y1_c = _screen_center(y1, d, aux)

    theta = _solve_screen_laplacian(y1_c, d, aux, w_base, w_base, lam=lam)
    theta = np.nan_to_num(theta, nan=0.0)
    th_c = _screen_center(theta[obs_m], d, aux)

    s1_sq = np.full(n_u, max(float((w_obs_base * (y1_c - th_c) ** 2).sum() / tot_w), 1.0))
    v_scr = np.ones(n_s, dtype=np.float64)

    for _ in range(n_iter):
        if student_nu is not None:
            r1 = y1_c - th_c
            ss1 = np.bincount(obs_s, weights=r1 * r1, minlength=n_s)
            v_scr = (student_nu + dof_scr) / (student_nu + ss1 / np.maximum(s1_sq[scr_u], 1e-6))

        w_eff = w_base * v_scr / np.maximum(s1_sq[scr_u], 1e-6)
        theta_new = _solve_screen_laplacian(y1_c, d, aux, w_eff, w_eff, lam=lam)
        if np.all(np.isnan(theta_new)):
            break
        theta = np.nan_to_num(theta_new, nan=0.0)
        th_c = _screen_center(theta[obs_m], d, aux)

        w_o = w_base[obs_s] * v_scr[obs_s]
        r1 = y1_c - th_c
        ssr1 = np.bincount(obs_u, weights=w_o * r1 * r1, minlength=n_u)
        s1_0 = max(float((w_o * r1 * r1).sum() / max(dof_u.sum(), 1.0)), 1e-3)
        s1_sq = (ssr1 + nu0 * s1_0) / (dof_u + nu0)

    m_w_raw = np.bincount(obs_m, weights=w_scr[obs_s], minlength=n_m)
    theta_out = np.where(m_w_raw > 0, theta, np.nan)
    if np.any(m_w_raw > 0):
        g_mean = float((w_scr[obs_s] * y_raw).sum() / max(w_scr[obs_s].sum(), 1.0))
        theta_out = theta_out - np.nanmean(theta_out) + g_mean

    if not return_cal:
        return theta_out
    alpha = _fit_user_shift_deconfounded(y_raw, theta_out, d, aux, w_scr)
    return theta_out, {
        "type": "shift",
        "alpha": alpha,
        "user_rel": 1.0 / s1_sq,
        "kept_users": np.ones(n_u, dtype=bool),
    }


def fit_g1_score_rank_prec_t(d, aux, w_scr, return_cal=False):
    return _fit_univariate_prec_core(d, aux, w_scr, return_cal=return_cal, use_rank=True, student_nu=4.0, use_timing=True)


def fit_g2_score_raw_prec_t(d, aux, w_scr, return_cal=False):
    return _fit_univariate_prec_core(d, aux, w_scr, return_cal=return_cal, use_rank=False, student_nu=4.0, use_timing=True)


def _fit_tanh_studt_core(d, aux, w_scr, return_cal=False, use_spans=True, scale=15.0, student_nu=4.0, n_iter=12, nu0=10.0, lam=1e-2):
    """Bounded tanh pairwise precision Laplacian with Student-t outlier weights & optional bivariate spans."""
    n_m, n_u = aux["n_m"], aux["n_u"]
    pa, pb, ps, pu = aux["pair_a"], aux["pair_b"], aux["pair_s"], aux["pair_u"]
    pw = w_scr[ps] * _timing_weights(d)[ps]
    obs_m = d["obs_model"]
    ma, mb = obs_m[pa], obs_m[pb]

    y_raw = d["obs_score"]
    y1 = _blom_transform(y_raw)
    d1 = np.tanh((y1[pa] - y1[pb]) / scale)

    if use_spans:
        sp_raw = -np.log1p(1.5 * d["obs_minor"].astype(np.float64) + 8.0 * d["obs_major"].astype(np.float64))
        y2 = _rescale_to_score_std(sp_raw, y1) if np.std(sp_raw) > 1e-6 else np.zeros_like(y1)
        d2 = np.tanh((y2[pa] - y2[pb]) / scale)
    else:
        d2 = None

    u_w = np.bincount(pu, weights=pw, minlength=n_u)
    tot_w = max(pw.sum(), 1.0)
    s1_sq = np.ones(n_u, dtype=np.float64)
    s2_sq = np.full(n_u, 2.0, dtype=np.float64)
    b2 = np.full(n_u, 0.5, dtype=np.float64)
    v1 = np.ones(len(pa), dtype=np.float64)
    v2 = np.ones(len(pa), dtype=np.float64)
    theta = np.zeros(n_m, dtype=np.float64)

    for _ in range(n_iter):
        w1 = pw * v1 / np.maximum(s1_sq[pu], 1e-4)
        if use_spans:
            w2 = pw * v2 / np.maximum(s2_sq[pu], 1e-4)
            b2_p = b2[pu]
            w_L = w1 + w2 * (b2_p ** 2)
            rhs_p = w1 * d1 + w2 * b2_p * d2
        else:
            w_L = w1
            rhs_p = w1 * d1

        L = np.zeros((n_m, n_m), dtype=np.float64)
        rhs = np.zeros(n_m, dtype=np.float64)
        np.add.at(L, (ma, ma), w_L)
        np.add.at(L, (mb, mb), w_L)
        np.add.at(L, (ma, mb), -w_L)
        np.add.at(L, (mb, ma), -w_L)
        np.add.at(rhs, ma, rhs_p)
        np.add.at(rhs, mb, -rhs_p)
        diag = np.diag(L)
        active = diag > 1e-12
        if np.sum(active) < 2:
            break
        sub_L = L[np.ix_(active, active)] + lam * np.eye(int(np.sum(active)))
        sol = np.linalg.solve(sub_L, rhs[active])
        sol -= sol.mean()
        theta[:] = 0.0
        theta[active] = sol

        td = theta[ma] - theta[mb]
        r1 = d1 - td
        if student_nu is not None:
            v1 = (student_nu + 1.0) / (student_nu + (r1 * r1) / np.maximum(s1_sq[pu], 1e-4))
        w1_o = pw * v1
        s1_0 = max(float((w1_o * r1 * r1).sum() / tot_w), 1e-4)
        s1_sq = (np.bincount(pu, weights=w1_o * r1 * r1, minlength=n_u) + nu0 * s1_0) / (u_w + nu0)

        if use_spans:
            b2 = np.clip(
                np.bincount(pu, weights=pw * v2 * td * d2, minlength=n_u)
                / np.maximum(np.bincount(pu, weights=pw * v2 * td * td, minlength=n_u) + s2_sq * 4.0, 1e-8),
                0.0, 2.0
            )
            r2 = d2 - b2[pu] * td
            if student_nu is not None:
                v2 = (student_nu + 1.0) / (student_nu + (r2 * r2) / np.maximum(s2_sq[pu], 1e-4))
            w2_o = pw * v2
            s2_0 = max(float((w2_o * r2 * r2).sum() / tot_w), 1e-4)
            s2_sq = (np.bincount(pu, weights=w2_o * r2 * r2, minlength=n_u) + nu0 * s2_0) / (u_w + nu0)

    m_w = np.bincount(obs_m, weights=w_scr[d["obs_screen"]], minlength=n_m)
    theta_out = np.where(m_w > 0, theta, np.nan)
    if not return_cal:
        return theta_out
    return theta_out, {"type": "ordinal", "kept_users": np.ones(n_u, dtype=bool)}


def fit_g3_biv_tanh_studt(d, aux, w_scr, return_cal=False):
    return _fit_tanh_studt_core(d, aux, w_scr, return_cal=return_cal, use_spans=True, scale=15.0, student_nu=4.0)


def fit_g4_score_tanh_studt(d, aux, w_scr, return_cal=False):
    return _fit_tanh_studt_core(d, aux, w_scr, return_cal=return_cal, use_spans=False, scale=15.0, student_nu=4.0)


def fit_a1_biv_raw_prec_t(d, aux, w_scr, return_cal=False):
    return _fit_bivariate_contrast_core(d, aux, w_scr, return_cal=return_cal, use_rank=False, student_nu=4.0, use_timing=True, fit_beta=False)


def fit_a2_biv_rank_prec_gauss(d, aux, w_scr, return_cal=False):
    return _fit_bivariate_contrast_core(d, aux, w_scr, return_cal=return_cal, use_rank=True, student_nu=None, use_timing=True, fit_beta=False)


def fit_a3_biv_rank_prec_notime(d, aux, w_scr, return_cal=False):
    return _fit_bivariate_contrast_core(d, aux, w_scr, return_cal=return_cal, use_rank=True, student_nu=4.0, use_timing=False, fit_beta=False)


def fit_g5_hybrid_f5_davidson(d, aux, w_scr, return_cal=False):
    """50/50 z-standardized ensemble of F5 (bivariate cardinal) and O1 (tie-aware Davidson Crowd-BT)."""
    th1 = fit_f5_biv_rank_prec_t(d, aux, w_scr, return_cal=False)
    th2 = fit_o1_davidson_crowd_bt(d, aux, w_scr, return_cal=False)
    ok = (~np.isnan(th1)) & (~np.isnan(th2))
    theta = np.full_like(th1, np.nan)
    if np.sum(ok) >= 2:
        z1 = (th1[ok] - np.mean(th1[ok])) / max(float(np.std(th1[ok])), 1e-6)
        z2 = (th2[ok] - np.mean(th2[ok])) / max(float(np.std(th2[ok])), 1e-6)
        theta[ok] = 0.5 * z1 + 0.5 * z2
    if not return_cal:
        return theta
    return theta, {"type": "ordinal", "kept_users": np.ones(aux["n_u"], dtype=bool)}


ROUND3B_METHODS = {
    "G1_score_rank_prec_t": fit_g1_score_rank_prec_t,
    "G2_score_raw_prec_t": fit_g2_score_raw_prec_t,
    "G3_biv_tanh_studt": fit_g3_biv_tanh_studt,
    "G4_score_tanh_studt": fit_g4_score_tanh_studt,
    "A1_biv_raw_prec_t": fit_a1_biv_raw_prec_t,
    "A2_biv_rank_prec_g": fit_a2_biv_rank_prec_gauss,
    "A3_biv_rank_prec_nt": fit_a3_biv_rank_prec_notime,
    "G5_hybrid_f5_dav": fit_g5_hybrid_f5_davidson,
}


# =============================================================================
# Unified Evaluation Suite (Power + Validity Triad)
# =============================================================================

def count_clusters_from_sig_matrix(theta, sig_mat):
    """Exact cluster counting from 02b-analyze_results.py lines 254-268."""
    valid = np.where(~np.isnan(theta))[0]
    if len(valid) < 2:
        return 0, 0
    order = valid[np.argsort(-theta[valid])]
    M = len(order)
    local_c = 0
    global_c = 0
    for i in range(M - 1):
        if sig_mat[order[i], order[i + 1]]:
            local_c += 1
        # Global cluster cut after i iff ALL 0..i sig > ALL i+1..M-1
        up = order[:i + 1]
        dn = order[i + 1:]
        if np.all(sig_mat[np.ix_(up, dn)]):
            global_c += 1
    return local_c, global_c


def bootstrap_sig_matrix(d, aux, method_fn, B=200, seed=42):
    """Unified segment-level screen bootstrap refitting method_fn B times."""
    rng = np.random.default_rng(seed)
    n_s = aux["n_s"]
    n_m = aux["n_m"]

    w_full = np.ones(n_s, dtype=np.float64)
    theta_full = method_fn(d, aux, w_full, return_cal=False)

    boot_thetas = np.empty((B, n_m), dtype=np.float64)
    for b in range(B):
        idx = rng.integers(0, n_s, size=n_s)
        w_b = np.bincount(idx, minlength=n_s).astype(np.float64)
        boot_thetas[b] = method_fn(d, aux, w_b, return_cal=False)

    # Pairwise 5th percentile of (theta_A - theta_B) > 0
    sig_mat = np.zeros((n_m, n_m), dtype=bool)
    for a in range(n_m):
        if np.isnan(theta_full[a]):
            continue
        diffs = boot_thetas[:, a:a + 1] - boot_thetas  # (B, n_m)
        # Fast quantile ignoring NaNs
        valid_cnt = np.sum(~np.isnan(diffs), axis=0)
        ok_b = valid_cnt >= max(10, B // 4)
        if np.any(ok_b):
            q05 = np.nanpercentile(diffs[:, ok_b], 5.0, axis=0)
            sig_mat[a, ok_b] = q05 > 0.0
        sig_mat[a, a] = False

    return theta_full, sig_mat


def legacy_02b_clusters(d, aux):
    """Exact legacy 02b-analyze_results.py cluster count on baseline_02a for reference."""
    n_s = aux["n_s"]
    n_m = aux["n_m"]
    n_i = aux["n_i"]
    w_full = np.ones(n_s, dtype=np.float64)
    banned = _compute_02a_ban_mask(d, aux, w_full)

    # Build per-model item score matrix (n_m, n_i) with NaN for missing
    keep = ~banned[d["obs_user"]]
    obs_m = d["obs_model"][keep]
    obs_i = d["obs_item"][keep]
    obs_y = d["obs_score"][keep]

    im_sum = np.zeros((n_m, n_i), dtype=np.float64)
    im_cnt = np.zeros((n_m, n_i), dtype=np.float64)
    np.add.at(im_sum, (obs_m, obs_i), obs_y)
    np.add.at(im_cnt, (obs_m, obs_i), 1.0)
    mat = np.where(im_cnt > 0, im_sum / np.maximum(im_cnt, 1.0), np.nan)
    theta = np.nanmean(mat, axis=1)

    rng = np.random.default_rng(0)
    sig_mat = np.zeros((n_m, n_m), dtype=bool)
    for a in range(n_m):
        va = mat[a][~np.isnan(mat[a])]
        for b in range(n_m):
            if a == b:
                continue
            both = (~np.isnan(mat[a])) & (~np.isnan(mat[b]))
            diffs = mat[a, both] - mat[b, both]
            passed = False
            if len(diffs) >= 2 and np.any(diffs > 0):
                try:
                    res = scipy.stats.bootstrap(
                        (diffs,), statistic=np.mean, vectorized=True,
                        n_resamples=100, confidence_level=0.95, alternative="greater",
                        random_state=rng
                    )
                    if res.confidence_interval.low > 0:
                        passed = True
                except ValueError:
                    pass
            if not passed:
                vb = mat[b][~np.isnan(mat[b])]
                if len(va) >= 2 and len(vb) >= 2:
                    try:
                        res = scipy.stats.bootstrap(
                            (va, vb), statistic=lambda x, y, axis=-1: np.mean(x, axis=axis) - np.mean(y, axis=axis),
                            vectorized=True, n_resamples=100, confidence_level=0.95, alternative="greater",
                            random_state=rng
                        )
                        if res.confidence_interval.low > 0:
                            passed = True
                    except ValueError:
                        pass
            sig_mat[a, b] = passed

    return count_clusters_from_sig_matrix(theta, sig_mat)


def make_null_permuted_lp(d, seed=0, center_screens=True):
    """Within-screen permutation of model labels.
    If center_screens=True, removes screen-mean carryover (pure calibration null: true diff = 0 for ALL methods).
    If center_screens=False, preserves raw screen means (tests immunity to dynamic-assignment screen confounding).
    """
    rng = np.random.default_rng(seed)
    d_null = dict(d)
    obs_m = d["obs_model"].copy()
    for st, k in zip(d["scr_start"], d["scr_len"]):
        if k > 1:
            obs_m[st:st + k] = rng.permutation(obs_m[st:st + k])
    d_null["obs_model"] = obs_m
    if center_screens:
        # Remove screen mean and add back global mean so E[y | screen] is identical across all screens
        n_s = len(d["scr_user"])
        sc = d["obs_screen"]
        y = d["obs_score"]
        sc_cnt = np.bincount(sc, minlength=n_s)
        sc_sum = np.bincount(sc, weights=y, minlength=n_s)
        sc_mean = (sc_sum / np.maximum(sc_cnt, 1))[sc]
        d_null["obs_score"] = y - sc_mean + float(y.mean())
    aux_null = precompute_lp_aux(d_null)
    return d_null, aux_null


def evaluate_split_half(d, aux, method_fn, n_splits=5, B_rev=100, seed=100):
    """Disjoint-annotator split-half Kendall tau, Top-1/Top-3 overlap, and sign-reversal rate."""
    n_u = aux["n_u"]
    if n_u < 4:
        return None
    rng = np.random.default_rng(seed)
    # Sort users by screen count and pair off so halves are balanced in volume
    u_cnt = np.bincount(d["scr_user"], minlength=n_u)
    u_order = np.argsort(-u_cnt)

    taus, top1s, top3s = [], [], []
    rev_num = 0
    rev_den = 0

    for sp in range(n_splits):
        half_a = np.zeros(n_u, dtype=bool)
        for p in range(0, n_u - 1, 2):
            if rng.random() < 0.5:
                half_a[u_order[p]] = True
            else:
                half_a[u_order[p + 1]] = True
        if n_u % 2 == 1:
            half_a[u_order[-1]] = rng.random() < 0.5

        w_a = half_a[d["scr_user"]].astype(np.float64)
        w_b = (~half_a[d["scr_user"]]).astype(np.float64)

        th_a = method_fn(d, aux, w_a, return_cal=False)
        th_b = method_fn(d, aux, w_b, return_cal=False)
        both = (~np.isnan(th_a)) & (~np.isnan(th_b))
        if np.sum(both) < 3:
            continue
        ta, tb = th_a[both], th_b[both]
        tau = scipy.stats.kendalltau(ta, tb).statistic
        if not np.isnan(tau):
            taus.append(float(tau))
        ord_a = np.argsort(-ta)
        ord_b = np.argsort(-tb)
        top1s.append(1.0 if ord_a[0] == ord_b[0] else 0.0)
        k3 = min(3, len(ord_a))
        top3s.append(len(set(ord_a[:k3]) & set(ord_b[:k3])) / k3)

        # On first split, compute sign-reversal rate of significant wins in Half A checked on Half B
        if sp == 0 and B_rev > 0:
            idx_a = np.where(w_a > 0)[0]
            if len(idx_a) >= 10:
                boot_a = np.empty((B_rev, aux["n_m"]), dtype=np.float64)
                for b in range(B_rev):
                    draw = idx_a[rng.integers(0, len(idx_a), size=len(idx_a))]
                    wb_draw = np.bincount(draw, minlength=aux["n_s"]).astype(np.float64)
                    boot_a[b] = method_fn(d, aux, wb_draw, return_cal=False)
                valid_m = np.where(both)[0]
                for ia in valid_m:
                    diffs = boot_a[:, ia:ia + 1] - boot_a[:, valid_m]
                    ok = np.sum(~np.isnan(diffs), axis=0) >= max(10, B_rev // 4)
                    if np.any(ok):
                        q05 = np.nanpercentile(diffs[:, ok], 5.0, axis=0)
                        sig_js = valid_m[ok][q05 > 0.0]
                        for jb in sig_js:
                            if ia == jb:
                                continue
                            rev_den += 1
                            if th_b[jb] > th_b[ia]:
                                rev_num += 1

    if not taus:
        return None
    return {
        "tau": float(np.mean(taus)),
        "top1": float(np.mean(top1s)),
        "top3": float(np.mean(top3s)),
        "rev_num": rev_num,
        "rev_den": rev_den,
    }


def apply_calibration(cal, u_arr, y_arr):
    ctype = cal["type"]
    if ctype == "identity":
        return y_arr.copy()
    elif ctype == "shift":
        return y_arr - cal["alpha"][u_arr]
    elif ctype == "affine":
        # z-score rescaled back to global mean/std
        z = (y_arr - cal["u_mu"][u_arr]) / np.maximum(cal["u_std"][u_arr], 1.0)
        return cal["g_mu"] + cal["g_std"] * z
    elif ctype == "affine_ds":
        b = np.maximum(cal["beta"][u_arr], 0.25)
        return (y_arr - cal["alpha"][u_arr]) / b
    return None


def evaluate_duplicate_cv(d, aux, method_fn, n_folds=5, seed=200):
    """5-fold CV over items: held-out duplicate (item, model) pairwise MAE, Pearson r, coverage."""
    n_i = aux["n_i"]
    if n_i < n_folds:
        return None
    rng = np.random.default_rng(seed)
    item_fold = rng.integers(0, n_folds, size=n_i)

    # First check if method is ordinal
    _, test_cal = method_fn(d, aux, np.ones(aux["n_s"], dtype=np.float64), return_cal=True)
    if test_cal.get("type") == "ordinal":
        return None

    total_dup_pairs = 0
    kept_dup_pairs = 0
    abs_diffs = []
    pair_x = []
    pair_y = []
    pair_w = []

    for f in range(n_folds):
        is_val_scr = item_fold[d["scr_item"]] == f
        w_tr = (~is_val_scr).astype(np.float64)
        if w_tr.sum() < 10:
            continue
        _, cal = method_fn(d, aux, w_tr, return_cal=True)
        kept_u = cal.get("kept_users", np.ones(aux["n_u"], dtype=bool))
        user_rel = cal.get("user_rel", None)

        val_obs = item_fold[d["obs_item"]] == f
        if not np.any(val_obs):
            continue
        vo_u = d["obs_user"][val_obs]
        vo_im = aux["inv_im"][val_obs]
        vo_y = d["obs_score"][val_obs]
        vo_cal = apply_calibration(cal, vo_u, vo_y)

        # Group by (item, model) -> {user: cal_score}
        grp_all = collections.defaultdict(dict)
        for im, u, c in zip(vo_im, vo_u, vo_cal):
            grp_all[int(im)][int(u)] = float(c)

        for u_dict in grp_all.values():
            if len(u_dict) < 2:
                continue
            ulist = list(u_dict.items())
            for i in range(len(ulist)):
                u1, c1 = ulist[i]
                for j in range(i + 1, len(ulist)):
                    u2, c2 = ulist[j]
                    total_dup_pairs += 1
                    if not (kept_u[u1] and kept_u[u2]):
                        continue
                    kept_dup_pairs += 1
                    abs_diffs.append(abs(c1 - c2))
                    pair_x.append(c1)
                    pair_y.append(c2)
                    if user_rel is not None:
                        pair_w.append(float(math.sqrt(user_rel[u1] * user_rel[u2])))
                    else:
                        pair_w.append(1.0)

    if kept_dup_pairs < 5:
        return None
    px = np.array(pair_x, dtype=np.float64)
    py = np.array(pair_y, dtype=np.float64)
    pw = np.array(pair_w, dtype=np.float64)
    ad = np.array(abs_diffs, dtype=np.float64)

    # Symmetric Pearson r (equivalent to ICC for exchangeable annotators)
    sx = np.concatenate([px, py])
    sy = np.concatenate([py, px])
    r = float(np.corrcoef(sx, sy)[0, 1]) if np.std(sx) > 1e-8 else float("nan")
    w_mae = float(np.sum(pw * ad) / np.sum(pw)) if np.sum(pw) > 0 else float(np.mean(ad))
    return {
        "mae": float(np.mean(ad)),
        "w_mae": w_mae,
        "r": r,
        "cov": float(kept_dup_pairs / max(total_dup_pairs, 1)),
        "n_pairs": kept_dup_pairs,
    }


def evaluate_single_lp(args):
    lp_name, d, method_names, B_boot, n_null, n_splits = args
    aux = precompute_lp_aux(d)
    res = {"lp": lp_name, "methods": {}}

    # Pre-generate null permutations (pure calibration null + screen-confounding null)
    null_lps = [make_null_permuted_lp(d, seed=1000 + k, center_screens=True) for k in range(n_null)]
    scr_null_lp = make_null_permuted_lp(d, seed=1999, center_screens=False)

    # Baseline theta for shift comparison
    th_base = CORE_METHODS["M1_baseline_02a"](d, aux, np.ones(aux["n_s"]), return_cal=False)
    leg_loc, leg_glob = legacy_02b_clusters(d, aux)
    res["legacy_02b"] = (leg_loc, leg_glob)

    for mname in method_names:
        mfn = ALL_METHODS[mname]
        # 1. Real clusters via unified bootstrap
        th_full, sig_mat = bootstrap_sig_matrix(d, aux, mfn, B=B_boot, seed=42)
        loc_c, glob_c = count_clusters_from_sig_matrix(th_full, sig_mat)

        # 2. Null permutation check
        null_fp = 0
        null_tot = 0
        null_loc = 0
        null_glob = 0
        for k, (d_null, aux_null) in enumerate(null_lps):
            th_n, sig_n = bootstrap_sig_matrix(d_null, aux_null, mfn, B=B_boot, seed=2000 + k)
            nl, ng = count_clusters_from_sig_matrix(th_n, sig_n)
            null_loc += nl
            null_glob += ng
            valid_n = np.where(~np.isnan(th_n))[0]
            M_n = len(valid_n)
            if M_n >= 2:
                sub = sig_n[np.ix_(valid_n, valid_n)]
                null_fp += int(sub.sum())
                null_tot += M_n * (M_n - 1)

        # 2b. Screen-confounding null check (raw screen means preserved)
        th_sn, sig_sn = bootstrap_sig_matrix(scr_null_lp[0], scr_null_lp[1], mfn, B=min(100, B_boot), seed=2999)
        valid_sn = np.where(~np.isnan(th_sn))[0]
        M_sn = len(valid_sn)
        snull_fp = int(sig_sn[np.ix_(valid_sn, valid_sn)].sum()) if M_sn >= 2 else 0
        snull_tot = M_sn * (M_sn - 1) if M_sn >= 2 else 0

        # 3. Split-half agreement
        sh = evaluate_split_half(d, aux, mfn, n_splits=n_splits, B_rev=min(100, B_boot), seed=100)

        # 4. Held-out duplicate-item CV
        dup = evaluate_duplicate_cv(d, aux, mfn, n_folds=5, seed=200)

        # 5. Shift vs baseline_02a
        both = (~np.isnan(th_full)) & (~np.isnan(th_base))
        base_tau = float(scipy.stats.kendalltau(th_full[both], th_base[both]).statistic) if np.sum(both) >= 3 else float("nan")
        top1_same = int(np.nanargmax(th_full) == np.nanargmax(th_base)) if not np.all(np.isnan(th_full)) else 0
        top1_model = d["models"][int(np.nanargmax(th_full))] if not np.all(np.isnan(th_full)) else ""

        res["methods"][mname] = {
            "local_c": loc_c,
            "global_c": glob_c,
            "null_fp": null_fp,
            "null_tot": null_tot,
            "null_loc": null_loc / max(n_null, 1),
            "null_glob": null_glob / max(n_null, 1),
            "snull_fp": snull_fp,
            "snull_tot": snull_tot,
            "sh": sh,
            "dup": dup,
            "base_tau": base_tau,
            "top1_same": top1_same,
            "top1_model": top1_model,
        }
    return res


ALL_METHODS = {**CORE_METHODS, **ROUND2_METHODS, **ROUND3_METHODS, **ROUND3B_METHODS}


def aggregate_and_print(results, method_names, title="Benchmark Summary"):
    print(f"\n=== {title} ({len(results)} LPs) ===")
    leg_loc = sum(r["legacy_02b"][0] for r in results)
    leg_glob = sum(r["legacy_02b"][1] for r in results)
    print(f"Reference legacy 02b (OR-test, B=100) on baseline_02a: local={leg_loc}, global={leg_glob}")
    hdr = (
        f"{'Method':<22} {'GlobC':>5} {'LocC':>5} {'NullFPR':>7} {'ScrFPR':>7} {'SpurG':>5} "
        f"{'SH_tau':>6} {'Top1':>5} {'Top3':>5} {'Rev%':>5} "
        f"{'DupMAE':>6} {'wMAE':>6} {'DupR':>5} {'Cov%':>5} {'vsB':>5} {'#1chg':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    summary_rows = []
    for mname in method_names:
        glob_c = sum(r["methods"][mname]["global_c"] for r in results)
        loc_c = sum(r["methods"][mname]["local_c"] for r in results)
        n_fp = sum(r["methods"][mname]["null_fp"] for r in results)
        n_tot = sum(r["methods"][mname]["null_tot"] for r in results)
        fpr = 100.0 * n_fp / max(n_tot, 1)
        sn_fp = sum(r["methods"][mname]["snull_fp"] for r in results)
        sn_tot = sum(r["methods"][mname]["snull_tot"] for r in results)
        sfpr = 100.0 * sn_fp / max(sn_tot, 1)
        spur_g = sum(r["methods"][mname]["null_glob"] for r in results)

        sh_list = [r["methods"][mname]["sh"] for r in results if r["methods"][mname]["sh"] is not None]
        sh_tau = np.mean([x["tau"] for x in sh_list]) if sh_list else float("nan")
        sh_t1 = 100.0 * np.mean([x["top1"] for x in sh_list]) if sh_list else float("nan")
        sh_t3 = 100.0 * np.mean([x["top3"] for x in sh_list]) if sh_list else float("nan")
        rev_num = sum(x["rev_num"] for x in sh_list)
        rev_den = sum(x["rev_den"] for x in sh_list)
        rev_pct = 100.0 * rev_num / max(rev_den, 1) if rev_den > 0 else float("nan")

        dup_list = [r["methods"][mname]["dup"] for r in results if r["methods"][mname]["dup"] is not None]
        dup_mae = np.mean([x["mae"] for x in dup_list]) if dup_list else float("nan")
        dup_wmae = np.mean([x["w_mae"] for x in dup_list]) if dup_list else float("nan")
        dup_r = np.mean([x["r"] for x in dup_list if not np.isnan(x["r"])]) if dup_list else float("nan")
        dup_cov = 100.0 * np.mean([x["cov"] for x in dup_list]) if dup_list else float("nan")

        base_tau = np.nanmean([r["methods"][mname]["base_tau"] for r in results])
        top1_chg = sum(1 - r["methods"][mname]["top1_same"] for r in results)

        def f(v, fmt):
            return "  n/a" if (isinstance(v, float) and math.isnan(v)) else format(v, fmt)

        print(
            f"{mname:<22} {glob_c:>5d} {loc_c:>5d} {fpr:>6.2f}% {sfpr:>6.2f}% {spur_g:>5.1f} "
            f"{f(sh_tau, '.3f'):>6} {f(sh_t1, '.1f'):>5} {f(sh_t3, '.1f'):>5} {f(rev_pct, '.2f'):>5} "
            f"{f(dup_mae, '.2f'):>6} {f(dup_wmae, '.2f'):>6} {f(dup_r, '.3f'):>5} {f(dup_cov, '.1f'):>5} "
            f"{f(base_tau, '.3f'):>5} {top1_chg:>5d}"
        )
        summary_rows.append({
            "method": mname, "global_c": glob_c, "local_c": loc_c,
            "null_fpr_pct": round(fpr, 3), "scr_null_fpr_pct": round(sfpr, 3),
            "spurious_global": round(spur_g, 2),
            "sh_tau": round(sh_tau, 4) if not math.isnan(sh_tau) else "",
            "sh_top1_pct": round(sh_t1, 2) if not math.isnan(sh_t1) else "",
            "sh_top3_pct": round(sh_t3, 2) if not math.isnan(sh_t3) else "",
            "rev_pct": round(rev_pct, 3) if not math.isnan(rev_pct) else "",
            "dup_mae": round(dup_mae, 3) if not math.isnan(dup_mae) else "",
            "dup_wmae": round(dup_wmae, 3) if not math.isnan(dup_wmae) else "",
            "dup_r": round(dup_r, 4) if not math.isnan(dup_r) else "",
            "dup_cov_pct": round(dup_cov, 2) if not math.isnan(dup_cov) else "",
            "base_tau": round(base_tau, 4) if not math.isnan(base_tau) else "",
            "top1_changes": top1_chg,
        })
    return summary_rows


def run_benchmark(lp_subset=None, method_names=None, B_boot=200, n_null=2, n_splits=5, title="Benchmark"):
    t0 = time.time()
    parsed = parse_and_cache()
    if lp_subset is None:
        lp_names = sorted(parsed.keys(), key=lambda k: -len(parsed[k]["scr_user"]))
    else:
        lp_names = [lp for lp in lp_subset if lp in parsed]
    if method_names is None:
        method_names = list(CORE_METHODS.keys())

    tasks = [(lp, parsed[lp], method_names, B_boot, n_null, n_splits) for lp in lp_names]
    n_workers = min(len(tasks), max(1, os.cpu_count() - 1))
    results = []
    if n_workers > 1 and len(tasks) > 1:
        with multiprocessing.Pool(n_workers) as pool:
            for r in pool.imap_unordered(evaluate_single_lp, tasks):
                results.append(r)
                print(f"  done {r['lp']} ({len(results)}/{len(tasks)}, {time.time()-t0:.1f}s)", flush=True)
    else:
        for t in tasks:
            r = evaluate_single_lp(t)
            results.append(r)
            print(f"  done {r['lp']} ({len(results)}/{len(tasks)}, {time.time()-t0:.1f}s)", flush=True)
    results.sort(key=lambda r: r["lp"])

    summary = aggregate_and_print(results, method_names, title=title)
    print(f"Elapsed: {time.time() - t0:.1f}s (B={B_boot}, n_null={n_null}, workers={n_workers})")
    return results, summary


FINAL_METHODS = [
    "M0_unfiltered",
    "M1_baseline_02a",
    "M2_naive_zscore",
    "M3_additive_re",
    "M4_dawid_skene_em",
    "M5_crowd_bt",
    "O1_davidson_cbt",
    "C1_screen_fe",
    "F2_rank_studt_c2",
    "F5_biv_rank_prec_t",
    "F6_biv_cardinal_bt",
]


def save_results_csv(results, summary_rows, method_names):
    os.makedirs("compiled", exist_ok=True)
    with open("compiled/reeval_comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    per_lp_rows = []
    for r in results:
        lp = r["lp"]
        leg_loc, leg_glob = r["legacy_02b"]
        for mname in method_names:
            m = r["methods"][mname]
            sh = m["sh"]
            dup = m["dup"]
            per_lp_rows.append({
                "lp": lp,
                "method": mname,
                "global_c": m["global_c"],
                "local_c": m["local_c"],
                "legacy_02b_global_c": leg_glob,
                "legacy_02b_local_c": leg_loc,
                "null_fpr_pct": round(100.0 * m["null_fp"] / max(m["null_tot"], 1), 3),
                "scr_null_fpr_pct": round(100.0 * m["snull_fp"] / max(m["snull_tot"], 1), 3),
                "sh_tau": round(sh["tau"], 4) if sh is not None else "",
                "dup_mae": round(dup["mae"], 3) if dup is not None else "",
                "dup_wmae": round(dup["w_mae"], 3) if dup is not None else "",
                "dup_r": round(dup["r"], 4) if (dup is not None and not math.isnan(dup["r"])) else "",
                "base_tau": round(m["base_tau"], 4) if not math.isnan(m["base_tau"]) else "",
                "top1_model": m["top1_model"],
                "top1_same_as_base": m["top1_same"],
            })
    with open("compiled/reeval_per_lp.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_lp_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_lp_rows)
    print("Saved: compiled/reeval_comparison.csv and compiled/reeval_per_lp.csv")


def print_per_lp_highlights(results, champ="F5_biv_rank_prec_t", score_only="F2_rank_studt_c2"):
    print(f"\n=== Per-LP Highlights: M1_baseline_02a vs {champ} (and {score_only}) ===")
    print(f"{'LP':<24} {'BaseG':>5} {'ChmpG':>5} {'dG':>4} {'ScOnG':>5} {'vsB':>5}  {'Base #1':<24} -> {'Champ #1'}")
    print("-" * 105)
    diffs = []
    for r in results:
        b = r["methods"]["M1_baseline_02a"]
        c = r["methods"][champ]
        s = r["methods"][score_only]
        dg = c["global_c"] - b["global_c"]
        diffs.append((dg, r["lp"]))
        chg = " *" if c["top1_model"] != b["top1_model"] else ""
        print(
            f"{r['lp']:<24} {b['global_c']:>5d} {c['global_c']:>5d} {dg:>+4d} {s['global_c']:>5d} "
            f"{c['base_tau']:>5.3f}  {b['top1_model']:<24} -> {c['top1_model']}{chg}"
        )


if __name__ == "__main__":
    results, summary = run_benchmark(
        lp_subset=None,
        method_names=FINAL_METHODS,
        B_boot=300,
        n_null=2,
        n_splits=5,
        title="Final High-Precision Benchmark (All 23 LPs, B=300, n_null=2)",
    )
    save_results_csv(results, summary, FINAL_METHODS)
    print_per_lp_highlights(results)
