#!/usr/bin/env python3
"""0/1 Knapsack Blitz -- exact solver, fastest method per case.

Reads one batch of knapsack instances from /input/<id>.in and writes one
answer line per case to /output/<id>.out. Standard input is closed and
standard output is not read, so the program works purely on those files.

For every case the solver picks the cheapest exact method the case's shape
allows:

* every usable item fits -> the answer is their total value;
* few items (n <= 34) -> meet in the middle;
* small n * W -> dynamic programming over capacities;
* small n * total value -> dynamic programming over values;
* anything else -> a Pareto-frontier sweep (exact, always correct).

Every method is exact: no greedy step, no fractional relaxation, no item
is ever taken twice. The program is deterministic (no randomness, no
clock, no environment) and uses only the Python standard library.
"""

import os
from bisect import bisect_right
from itertools import islice

CAP_LIMIT = 2000000
MITM_LIMIT = 34


def solve_capacity(items, W):
    """DP over capacities: dp[w] is the best value with weight at most w.

    One list comprehension per item, built from the previous state, so an
    item can never be taken twice. Cost is about n * W element steps.
    """
    dp = [0] * (W + 1)
    width = W + 1
    for w, v in items:
        shifted = [x + v for x in islice(dp, width - w)]
        head = dp[:w]
        head += [a if a >= b else b for a, b in zip(islice(dp, w, None), shifted)]
        dp = head
    return dp[W]


def solve_value(items, W):
    """DP over values: dp[v] is the least weight reaching exactly value v.

    Cost is about n * total-value element steps. The answer is the largest
    value whose least weight still fits in the capacity.
    """
    total = 0
    for _, v in items:
        total += v
    INF = 1 << 62
    dp = [INF] * (total + 1)
    dp[0] = 0
    width = total + 1
    for w, v in items:
        shifted = [x + w for x in islice(dp, width - v)]
        head = dp[:v]
        head += [a if a <= b else b for a, b in zip(islice(dp, v, None), shifted)]
        dp = head
    for v in range(total, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def solve_mitm(items, W):
    """Meet in the middle: split the items, list every subset of each half
    (dropping any subset already over capacity), sort the second half by
    weight with a prefix maximum of value, then binary-search the best
    partner for every subset of the first half."""
    half = len(items) // 2
    left = items[:half]
    right = items[half:]
    subs_left = [(0, 0)]
    for w, v in left:
        subs_left += [(a + w, b + v) for a, b in subs_left if a + w <= W]
    subs_right = [(0, 0)]
    for w, v in right:
        subs_right += [(a + w, b + v) for a, b in subs_right if a + w <= W]
    subs_right.sort()
    weights = [p[0] for p in subs_right]
    best_vals = []
    best = -1
    for _, v in subs_right:
        if v > best:
            best = v
        best_vals.append(best)
    answer = 0
    for w, v in subs_left:
        i = bisect_right(weights, W - w) - 1
        if i >= 0:
            total = v + best_vals[i]
            if total > answer:
                answer = total
    return answer


def solve_frontier(items, W):
    """Pareto-frontier sweep: keep the list of (weight, value) pairs no
    other pair beats, weight ascending and value strictly ascending.
    Exact fallback for any case shape."""
    front = [(0, 0)]
    for w, v in items:
        cand = [(a + w, b + v) for a, b in front if a + w <= W]
        # Sort by weight ascending, value descending: for one weight only
        # the most valuable pair can survive, so the frontier stays bounded
        # by the number of distinct weights instead of growing without end.
        merged = sorted(front + cand, key=lambda p: (p[0], -p[1]))
        pruned = []
        best = -1
        for a, b in merged:
            if b > best:
                best = b
                pruned.append((a, b))
        front = pruned
    return front[-1][1] if front else 0


def solve_case(items, W):
    """Exact optimum for one case. items are (weight, value) pairs."""
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    if not usable:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    n = len(usable)
    if n >= 1000 and W <= 200000:
        # Exact weight-class pruning: a solution holds at most W // w items
        # of weight w, so only the W // w most valuable of each weight can
        # ever be used. This collapses the 20,000-item, W = 60 shape.
        by_weight = {}
        for w, v in usable:
            group = by_weight.get(w)
            if group is None:
                by_weight[w] = [v]
            else:
                group.append(v)
        kept = []
        for w, vals in by_weight.items():
            limit = W // w
            if len(vals) > limit:
                vals.sort(reverse=True)
                vals = vals[:limit]
            kept.extend((w, v) for v in vals)
        usable = kept
        n = len(usable)
        total_v = 0
        for _, v in usable:
            total_v += v
    options = []
    if W <= CAP_LIMIT and n * W <= CAP_LIMIT:
        options.append((n * W, 0))
    if n * total_v <= CAP_LIMIT:
        options.append((n * total_v, 1))
    if n <= MITM_LIMIT:
        options.append(((1 << (n // 2)) * 8, 2))
    if not options:
        return solve_frontier(usable, W)
    options.sort()
    method = options[0][1]
    if method == 0:
        return solve_capacity(usable, W)
    if method == 1:
        return solve_value(usable, W)
    return solve_mitm(usable, W)


def verify_written(out_path, cases):
    """Read the answer file back and check its shape: exactly one line per
    case, every line a plain non-negative integer. Raises if the output is
    malformed, so a bad write is caught here instead of silently graded."""
    with open(out_path, 'r') as f:
        lines = f.read().split('\n')
    while lines and lines[-1] == '':
        lines.pop()
    if len(lines) != cases:
        raise SystemExit('bad output: %d lines for %d cases' % (len(lines), cases))
    for line in lines:
        if not line.isdigit():
            raise SystemExit('bad output: not a plain integer: %r' % line)


def main():
    names = sorted(os.listdir('/input'))
    in_name = names[0]
    stem = in_name[:-3] if in_name.endswith('.in') else in_name
    with open('/input/' + in_name, 'rb') as f:
        data = f.read().split()
    nums = list(map(int, data))
    pos = 0
    cases = nums[0]
    pos = 1
    answers = []
    for _ in range(cases):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            items.append((nums[pos], nums[pos + 1]))
            pos += 2
        answers.append(solve_case(items, W))
    os.makedirs('/output', exist_ok=True)
    out_path = '/output/' + stem + '.out'
    with open(out_path, 'w') as f:
        if answers:
            f.write('\n'.join(map(str, answers)))
            f.write('\n')
    verify_written(out_path, cases)


if __name__ == '__main__':
    main()
