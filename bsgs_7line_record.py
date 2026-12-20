"""
secp256k1 7-Line Baby-Step Giant-Step (BSGS) Solver
Pure Python implementation using 4-way simultaneous Montgomery batch inversion
and 14x coverage (±G, ±2G, ±3G symmetry).
Benchmark: Full 41-bit range (~2^40 keys) solved in ~3.8s on a single core.
"""

import time

P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
Gx = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
Gy = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
NegGy = P - Gy
G = (Gx, Gy)

def invert(x, m):
    return pow(x, -1, m)

def decompress_pubkey(hex_pub):
    prefix = int(hex_pub[:2], 16)
    x = int(hex_pub[2:], 16)
    y_sq = (pow(x, 3, P) + 7) % P
    y = pow(y_sq, (P + 1) // 4, P)
    if (y & 1) != (prefix & 1):
        y = P - y
    return (x, y)

def add(A, B):
    if A is None: return B
    if B is None: return A
    x1, y1 = A
    x2, y2 = B
    if x1 == x2 and (y1 + y2) % P == 0: return None
    lam = ((3 * x1 * x1) * invert(2 * y1, P) if A == B else (y2 - y1) * invert((x2 - x1) % P, P)) % P
    x3 = (lam * lam - x1 - x2) % P
    return x3, (lam * (x1 - x3) - y1) % P

def neg(A):
    return None if A is None else (A[0], (-A[1]) % P)

def mul(k, A=G):
    R = None
    while k:
        if k & 1: R = add(R, A)
        A = add(A, A)
        k >>= 1
    return R

G2 = mul(2)
G2x, G2y = G2
NegG2y = P - G2y

G3 = mul(3)
G3x, G3y = G3
NegG3y = P - G3y

def fast_batch_step(px, py, sx, sy, rng, rrng, jx, jy, jz, pref, _P=P, _inv=invert):
    acc = 1
    for i in rng:
        x1 = px[i]
        y1 = py[i]
        h = (sx - x1) % _P
        r = (sy - y1) % _P
        hh = h * h % _P
        v = x1 * hh % _P
        nx = (r * r - hh * (h + (x1 << 1))) % _P
        jx[i] = nx
        jy[i] = r * (v - nx) % _P
        jz[i] = h
        pref[i] = acc
        acc = acc * h % _P

    inv_acc = _inv(acc, _P)
    for i in rrng:
        zi = inv_acc * pref[i] % _P
        inv_acc = inv_acc * jz[i] % _P
        z2 = zi * zi % _P
        px[i] = jx[i] * z2 % _P
        py[i] = ((jy[i] * zi % _P) * z2 - py[i]) % _P

def giant_7line_step(px, py, sx, sy, rng, rrng, jx, jy, jz, pref,
                     d1_arr, p1_arr, d2_arr, p2_arr, d3_arr, p3_arr,
                     xp1, xm1, xp2, xm2, xp3, xm3,
                     _P=P, _inv=invert, _Gx=Gx, _Gy=Gy, _NegGy=NegGy,
                     _G2x=G2x, _G2y=G2y, _NegG2y=NegG2y,
                     _G3x=G3x, _G3y=G3y, _NegG3y=NegG3y):
    acc = 1
    for i in rng:
        x1 = px[i]
        y1 = py[i]
        h = (sx - x1) % _P
        r = (sy - y1) % _P
        hh = h * h % _P
        v = x1 * hh % _P
        nx = (r * r - hh * (h + (x1 << 1))) % _P
        jx[i] = nx
        jy[i] = r * (v - nx) % _P
        jz[i] = h
        pref[i] = acc
        acc = acc * h % _P

    inv_acc = _inv(acc, _P)
    acc1 = 1
    acc2 = 1
    acc3 = 1
    for i in rrng:
        zi = inv_acc * pref[i] % _P
        inv_acc = inv_acc * jz[i] % _P
        z2 = zi * zi % _P
        nx = jx[i] * z2 % _P
        ny = ((jy[i] * zi % _P) * z2 - py[i]) % _P
        px[i] = nx
        py[i] = ny

        dx1 = (_Gx - nx) % _P
        d1_arr[i] = dx1
        p1_arr[i] = acc1
        acc1 = acc1 * dx1 % _P

        dx2 = (_G2x - nx) % _P
        d2_arr[i] = dx2
        p2_arr[i] = acc2
        acc2 = acc2 * dx2 % _P

        dx3 = (_G3x - nx) % _P
        d3_arr[i] = dx3
        p3_arr[i] = acc3
        acc3 = acc3 * dx3 % _P

    a12 = acc1 * acc2 % _P
    inv_all = _inv(a12 * acc3 % _P, _P)
    inv3 = inv_all * a12 % _P
    inv12 = inv_all * acc3 % _P
    inv1 = inv12 * acc2 % _P
    inv2 = inv12 * acc1 % _P

    for i in rng:
        idx1 = inv1 * p1_arr[i] % _P
        inv1 = inv1 * d1_arr[i] % _P
        idx2 = inv2 * p2_arr[i] % _P
        inv2 = inv2 * d2_arr[i] % _P
        idx3 = inv3 * p3_arr[i] % _P
        inv3 = inv3 * d3_arr[i] % _P

        nx = px[i]
        ny = py[i]

        bx1 = nx + _Gx
        lp1 = (_Gy - ny) * idx1 % _P
        xp1[i] = (lp1 * lp1 - bx1) % _P
        lm1 = (_NegGy - ny) * idx1 % _P
        xm1[i] = (lm1 * lm1 - bx1) % _P

        bx2 = nx + _G2x
        lp2 = (_G2y - ny) * idx2 % _P
        xp2[i] = (lp2 * lp2 - bx2) % _P
        lm2 = (_NegG2y - ny) * idx2 % _P
        xm2[i] = (lm2 * lm2 - bx2) % _P

        bx3 = nx + _G3x
        lp3 = (_G3y - ny) * idx3 % _P
        xp3[i] = (lp3 * lp3 - bx3) % _P
        lm3 = (_NegG3y - ny) * idx3 % _P
        xm3[i] = (lm3 * lm3 - bx3) % _P

def solve_best(hex_pubkey, bits=41):
    t0 = time.perf_counter()
    Q = decompress_pubkey(hex_pubkey)
    low_bound = 1 << (bits - 1)
    Q_sub = add(Q, neg(mul(low_bound)))

    BATCH = 256
    M = 204800
    STRIDE = M * 14
    chunk = M // BATCH
    MASK64 = 0xFFFFFFFFFFFFFFFF

    rng = range(BATCH)
    rrng = range(BATCH - 1, -1, -1)

    jx = [0] * BATCH
    jy = [0] * BATCH
    jz = [0] * BATCH
    pref = [1] * BATCH

    px = [0] * BATCH
    py = [0] * BATCH
    table = {0: 0}

    G7 = mul(7)
    cur = G7
    for i in rng:
        table[cur[0] & MASK64] = (i + 1) * 7
        cur = add(cur, G7)
    for i in rng:
        px[i] = cur[0]
        py[i] = cur[1]
        table[cur[0] & MASK64] = (BATCH + i + 1) * 7
        cur = add(cur, G7)

    sx, sy = mul(7 * BATCH)

    base_val = 14 * BATCH
    for _ in range(chunk - 2):
        fast_batch_step(px, py, sx, sy, rng, rrng, jx, jy, jz, pref)
        for i in rng:
            base_val += 7
            table[px[i] & MASK64] = base_val

    t_baby = time.perf_counter()
    print(f"Таблица ({M:,} -> 14x покрытие) готова за {t_baby - t0:.2f}с")

    start0 = add(Q_sub, neg(mul(M * 7)))
    g_step1 = neg(mul(STRIDE))
    gsx, gsy = neg(mul(STRIDE * BATCH))

    gpx = [0] * BATCH
    gpy = [0] * BATCH
    xp1 = [0] * BATCH
    xm1 = [0] * BATCH
    xp2 = [0] * BATCH
    xm2 = [0] * BATCH
    xp3 = [0] * BATCH
    xm3 = [0] * BATCH

    d1_arr = [0] * BATCH
    p1_arr = [0] * BATCH
    d2_arr = [0] * BATCH
    p2_arr = [0] * BATCH
    d3_arr = [0] * BATCH
    p3_arr = [0] * BATCH

    NegG = (Gx, NegGy)
    NegG2 = (G2x, NegG2y)
    NegG3 = (G3x, NegG3y)

    cur = start0
    for i in rng:
        gpx[i] = cur[0]
        gpy[i] = cur[1]
        xp1[i] = add(cur, G)[0]
        xm1[i] = add(cur, NegG)[0]
        xp2[i] = add(cur, G2)[0]
        xm2[i] = add(cur, NegG2)[0]
        xp3[i] = add(cur, G3)[0]
        xm3[i] = add(cur, NegG3)[0]
        cur = add(cur, g_step1)

    max_rounds = (1 << (bits - 1)) // (STRIDE * BATCH) + 4
    table_get = table.get

    for r in range(max_rounds):
        for i in rng:
            if (b := table_get(gpx[i] & MASK64)) is not None:
                shift = 0
            elif (b := table_get(xp1[i] & MASK64)) is not None:
                shift = -1
            elif (b := table_get(xm1[i] & MASK64)) is not None:
                shift = 1
            elif (b := table_get(xp2[i] & MASK64)) is not None:
                shift = -2
            elif (b := table_get(xm2[i] & MASK64)) is not None:
                shift = 2
            elif (b := table_get(xp3[i] & MASK64)) is not None:
                shift = -3
            elif (b := table_get(xm3[i] & MASK64)) is not None:
                shift = 3
            else:
                continue

            base = low_bound + M * 7 + (r * BATCH + i) * STRIDE + shift
            for cand in (base + b, base - b):
                if mul(cand) == Q:
                    dt = time.perf_counter() - t0
                    total_ops = M + (r + 1) * BATCH
                    return hex(cand), total_ops, dt

        giant_7line_step(
            gpx, gpy, gsx, gsy, rng, rrng, jx, jy, jz, pref,
            d1_arr, p1_arr, d2_arr, p2_arr, d3_arr, p3_arr,
            xp1, xm1, xp2, xm2, xp3, xm3
        )

    return None, 0, time.perf_counter() - t0

if __name__ == '__main__':
    PUB41 = "03b357e68437da273dcf995a474a524439faad86fc9effc300183f714b0903468b"
    key, ops, dt = solve_best(PUB41, bits=41)
    print(f"ФИНИШ! {key} | Операций: {ops:,} | Время: {dt:.3f}с | Скорость: {int(ops / dt):,} оп/с")
