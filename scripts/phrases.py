from scipy.ndimage import gaussian_filter1d


def join(ev, limit, attack=False):
    res = []
    prev = {}
    for a, b, p, v in sorted(ev):
        if (
            p in prev
            and a - prev[p][1] < limit
            and (
                not attack
                or a - prev[p][0] < 0.39
                or (v < prev[p][3] * 0.94 and a - prev[p][1] < 0.048)
            )
        ):
            prev[p][1] = max(b, prev[p][1])
            prev[p][3] = round(0.7 * prev[p][3] + 0.3 * v)
        else:
            z = [a, b, p, v]
            res.append(z)
            prev[p] = z
    return res


def mono(ev, bass=False):
    ev = join(ev, 0.164 if not bass else 0.145)
    for _ in range(2):
        res = []
        for i, (a, b, p, v) in enumerate(ev):
            if res and i < len(ev) - 1 and not bass:
                before = res[-1]
                after = ev[i + 1]
                if b - a < 0.155 and a - before[1] < 0.095 and after[0] - b < 0.115:
                    if before[2] == after[2] or (
                        b - a < 0.122
                        and abs(p - before[2]) >= 6
                        and abs(p - after[2]) >= 6
                    ):
                        before[1] = after[0]
                        continue
                    if (
                        abs(p - before[2]) <= 2
                        and b - a < 0.111
                        and before[1] - before[0] > 0.15
                    ):
                        before[1] = b
                        continue
            res.append([a, b, p, v])
        ev = join(res, 0.065)
    for i, (a, b, p, v) in enumerate(ev[:-1]):
        gap = ev[i + 1][0] - b
        if gap < (0.18 if bass else 0.201):
            ev[i][1] = ev[i + 1][0] + (0.032 if not bass else 0.009)
        elif not bass:
            ev[i][1] = b + 0.034
    vals = gaussian_filter1d([float(x[3]) for x in ev], 1.7)
    for n, (a, b, p, v) in enumerate(ev):
        ev[n][3] = round(0.52 * vals[n] + 0.48 * v)
    return ev
