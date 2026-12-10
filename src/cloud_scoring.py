#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Topology-guided cloud scoring (paper Eqs. 1-3).

- l2_normalize: unit-normalize mean-pooled trajectory representations (Eq. 1).
- successful_merge_components: early-H0 components of one reference cloud.
  Pairwise edges are processed in ascending Euclidean distance with union-find,
  stopping after ceil(rho * (N - 1)) successful merges (rho = --merge-frac).
- valid_components: drop components smaller than --min-core-size; if none
  survive, keep the largest component.
- component_logdensity: S_r^c(z) in Eq. (2), the log of the size-weighted mean
  of exp(-dist^p / tau) over the q nearest components
  (q = --top-m, p = --power, tau = --bandwidth, weights = component sizes).
- score_one_bank: S_r^+ and S_r^- for every candidate in one reference bank;
  the caller averages S_r^+ - lambda_neg * S_r^- over banks (Eq. 3).
"""

import math

import numpy as np
import torch


def l2_normalize(x, eps=1e-12):
    return x / x.norm(dim=1, keepdim=True).clamp_min(eps)


class UF:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n
        self.members = {i: [i] for i in range(n)}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        self.members[ra].extend(self.members[rb])
        del self.members[rb]
        return True


def successful_merge_components(points, merge_frac):
    n = points.shape[0]
    if n < 2:
        return 0.0, [list(range(n))]

    target = max(1, int(math.ceil((n - 1) * merge_frac)))
    dmat = torch.cdist(points, points, p=2)
    iu = torch.triu_indices(n, n, offset=1)
    dvals = dmat[iu[0], iu[1]].cpu().numpy()
    order = np.argsort(dvals, kind="mergesort")
    iu0 = iu[0].cpu().numpy()
    iu1 = iu[1].cpu().numpy()

    uf = UF(n)
    thr = 0.0
    merges = 0
    for idx in order:
        if uf.union(int(iu0[idx]), int(iu1[idx])):
            thr = float(dvals[idx])
            merges += 1
            if merges >= target:
                break

    comps = sorted([sorted(v) for v in uf.members.values()], key=len, reverse=True)
    return thr, comps


def valid_components(comps, min_core_size):
    keep = [c for c in comps if len(c) >= min_core_size]
    return keep if keep else ([comps[0]] if comps else [])


def component_logdensity(x, support, comps, args):
    cols, sizes = [], []
    for comp in comps:
        idx = torch.tensor(comp, dtype=torch.long, device=support.device)
        d = torch.cdist(x, support.index_select(0, idx), p=2).min(dim=1).values
        cols.append(d)
        sizes.append(len(comp))

    dmat = torch.stack(cols, dim=1)
    # Each component is weighted by its size.
    weights = torch.tensor(sizes, dtype=torch.float32, device=dmat.device)

    if args.top_m > 0:
        kk = min(args.top_m, dmat.shape[1])
        vals, idx = torch.topk(dmat, k=kk, largest=False, dim=1)
        w = weights[idx]
    else:
        vals = dmat
        w = weights[None, :].expand_as(dmat)

    logits = torch.log(w.clamp_min(1e-12)) - torch.pow(vals, args.power) / max(args.bandwidth, 1e-12)
    return torch.logsumexp(logits, dim=1) - torch.log(w.sum(dim=1).clamp_min(1e-12))


def score_one_bank(eval_hidden, sup_c, sup_w, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, comps_c0 = successful_merge_components(sup_c.cpu(), args.merge_frac)
    _, comps_w0 = successful_merge_components(sup_w.cpu(), args.merge_frac)
    comps_c = valid_components(comps_c0, args.min_core_size)
    comps_w = valid_components(comps_w0, args.min_core_size)

    sup_c = sup_c.to(device)
    sup_w = sup_w.to(device)

    C = np.zeros(eval_hidden.shape[0], dtype=np.float64)
    W = np.zeros(eval_hidden.shape[0], dtype=np.float64)

    for st in range(0, eval_hidden.shape[0], args.score_batch_size):
        xb = eval_hidden[st:st + args.score_batch_size].to(device)
        c = component_logdensity(xb, sup_c, comps_c, args)
        w = component_logdensity(xb, sup_w, comps_w, args)
        C[st:st + xb.shape[0]] = c.detach().cpu().numpy()
        W[st:st + xb.shape[0]] = w.detach().cpu().numpy()

    return C, W
