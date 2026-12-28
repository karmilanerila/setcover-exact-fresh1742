# Exact minimum set cover (T<=64 sets, U<=40 elements, M<=64 cases).
# Packed-gain greedy upper bound, quantized dual-ascent lower bound with
# swap cycles, branch and bound on the rarest uncovered element.
import sys, random, time
sys.setrecursionlimit(10000)

# Tuned defaults; argv key=value overrides remain for experiments.
P = {'cycles':28,'ascent':1,'greedy':0,'order':4,'tiebreak':1,'gainmax':5,'seedhash':1,'ascentgap':2}
GREEDY_TRIALS = P.get('greedy', 8)
ROOT_CYCLES = P.get('cycles', 0)      # dual ascent+swap cycles at root
NODE_ASCENT = P.get('ascent', 0)      # 1 = candidate ascent at node
DOMCHILD = P.get('dom', 0)
PACK_ASC = P.get('packasc', 0)
CAND_ORDER = P.get('candorder', 1)
Q = P.get('q',64)
nodes = 0

def solve(U, masks):
    global nodes
    full = (1 << U) - 1
    masks = list({m for m in masks if m})
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    masks.sort(key=int.bit_count, reverse=True)
    kept = []
    covermask = [0] * U
    for m in masks:
        inter = None
        mm = m
        while mm:
            l = mm & -mm
            cm = covermask[l.bit_length() - 1]
            inter = cm if inter is None else inter & cm
            if not inter:
                break
            mm ^= l
        if inter:
            continue
        bit = 1 << len(kept)
        kept.append(m)
        mm = m
        while mm:
            l = mm & -mm
            covermask[l.bit_length() - 1] |= bit
            mm ^= l
    masks = kept
    M = len(masks)
    co = [0] * U
    cover = [[] for _ in range(U)]
    emask = [0] * U
    for idx, m in enumerate(masks):
        mm = m
        while mm:
            l = mm & -mm
            e = l.bit_length() - 1
            co[e] |= m
            cover[e].append(idx)
            emask[e] |= 1 << (8 * idx)
            mm ^= l
    cover_t = [tuple(c) for c in cover]

    def greedy(wts=None):
        cov = 0
        chosen = []
        while cov != full:
            bi = -1
            bg = -1.0
            for i, m in enumerate(masks):
                g = (m & ~cov).bit_count()
                if wts:
                    g *= wts[i]
                if g > bg:
                    bg = g
                    bi = i
            cov |= masks[bi]
            chosen.append(bi)
        for i in list(reversed(chosen)):
            rest = 0
            for j in chosen:
                if j != i:
                    rest |= masks[j]
            if rest == full:
                chosen.remove(i)
        return len(chosen)

    # packed deterministic greedy
    gains0 = sum(emask)
    cov = 0
    chosen = []
    gp = gains0
    while cov != full:
        gb = gp.to_bytes(M, 'little')
        bi = gb.index(max(gb))
        new = masks[bi] & ~cov
        cov |= masks[bi]
        chosen.append(bi)
        mm = new
        while mm:
            l = mm & -mm
            gp -= emask[l.bit_length() - 1]
            mm ^= l
    for i in list(reversed(chosen)):
        rest = 0
        for j in chosen:
            if j != i:
                rest |= masks[j]
        if rest == full:
            chosen.remove(i)
    ub = len(chosen)
    rng = random.Random(999 + U * 7 + M + P.get('seedoff',0) + (P.get('seedhash',0) and (masks[0] & 0xffffff)))
    for _ in range(GREEDY_TRIALS):
        v = greedy([0.75 + rng.random() * 0.5 for _ in range(M)])
        if v < ub:
            ub = v
    order_asc = sorted(range(U), key=lambda e: (len(cover[e]), -co[e].bit_count())) if P.get('tiebreak') else sorted(range(U), key=lambda e: len(cover[e]))
    pack_order = sorted(range(U), key=lambda e: co[e].bit_count())
    # root dual weights via ascent + swap cycles (candidate sweeps)
    w0 = [0] * U
    if ROOT_CYCLES:
        ssum_r = [0] * M
        best = -1
        bestw = w0[:]
        order = list(range(U))
        cand_mask = full
        for cyc in range(ROOT_CYCLES):
            if P.get('candroot') and cyc:
                elems = []
                mm = cand_mask
                while mm:
                    l = mm & -mm
                    elems.append(l.bit_length() - 1)
                    mm ^= l
                keys = rng.randbytes(U)
                order = sorted(elems, key=keys.__getitem__)
            elif P.get('order',0)==1:
                order=sorted(range(U),key=w0.__getitem__,reverse=True)
            elif P.get('order',0)==2:
                order=sorted(range(U),key=lambda e:rng.random())
            elif P.get('order',0)==4:
                keys=rng.randbytes(U)
                order=sorted(range(U),key=keys.__getitem__)
            elif P.get('order',0)==3:
                order=order_asc[cyc%U:]+order_asc[:cyc%U] if False else list(range(U))
            else:
                # rotate deterministic order
                s=(cyc*7)%U
                order=list(range(s,U))+list(range(s))
            for e in order:
                d = Q - max(map(ssum_r.__getitem__, cover_t[e]))
                if d > 0:
                    w0[e] += d
                    for s in cover_t[e]:
                        ssum_r[s] += d
            tot = sum(w0)
            if tot > best:
                best = tot
                bestw = w0[:]
            cand_mask = 0
            for _ in range(U // P.get('swapdiv',2)):
                e = int(rng.random()*U)
                if w0[e] > 0:
                    d = 1+int(rng.random()*w0[e])
                    w0[e] -= d
                    cand_mask |= co[e]
                    for s in cover_t[e]:
                        ssum_r[s] -= d
        w0 = bestw
    ssum0 = [0] * M
    for e in range(U):
        if w0[e]:
            for s in cover_t[e]:
                ssum0[s] += w0[e]
    dsum0 = sum(w0)
    if (dsum0 + Q - 1) // Q >= ub:
        return ub

    memo = {}

    def can2(unc):
        e = (unc & -unc).bit_length() - 1
        for i in cover_t[e]:
            rest = unc & ~masks[i]
            if not rest:
                return True
            f = (rest & -rest).bit_length() - 1
            for j in cover_t[f]:
                if rest & ~masks[j] == 0:
                    return True
        return False

    def dfs(unc, budget, gpacked, w, ssum, dsum, cand_mask):
        global nodes
        nodes += 1
        if not unc:
            return True
        if budget <= 0:
            return False
        if dsum > budget * Q:
            return False
        pc = unc.bit_count()
        gb = gpacked.to_bytes(M, 'little')
        if budget <= P.get('gainmax', 99) and sum(sorted(gb, reverse=True)[:budget]) < pc:
            return False
        if PACK_ASC:
            rem = unc
            n = 0
            for e in pack_order:
                if (rem >> e) & 1:
                    n += 1
                    if n > budget:
                        return False
                    rem &= ~co[e]
                    if not rem:
                        break
        else:
            rem = unc
            n = 0
            while rem:
                l = rem & -rem
                n += 1
                if n > budget:
                    return False
                rem &= ~co[l.bit_length() - 1]
        if budget == 1:
            e = (unc & -unc).bit_length() - 1
            return any(unc & ~masks[i] == 0 for i in cover_t[e])
        if budget == 2:
            return can2(unc)
        seen = memo.get(unc)
        if seen is not None and seen >= budget:
            return False
        # node dual ascent on candidates
        if NODE_ASCENT and cand_mask and dsum > (budget - P.get('ascentgap',99)) * Q:
            w = w[:]
            ssum = ssum[:]
            mm = cand_mask & unc
            while mm:
                l = mm & -mm
                e = l.bit_length() - 1
                mm ^= l
                d = Q - max(map(ssum.__getitem__, cover_t[e]))
                if d > 0:
                    w[e] += d
                    dsum += d
                    if dsum > budget * Q:
                        return False
                    for s in cover_t[e]:
                        ssum[s] += d
        be = -1
        for e in order_asc:
            if (unc >> e) & 1:
                be = e
                break
        cand = cover_t[be]
        if DOMCHILD and len(cand) > 3:
            gains = [masks[i] & unc for i in cand]
            cand = [cand[i] for i in range(len(cand))
                    if not any(j != i and gains[i] & ~gains[j] == 0 and (gains[j] & ~gains[i] != 0 or j < i)
                               for j in range(len(cand)))]
        if CAND_ORDER:
            cand = sorted(cand, key=gb.__getitem__, reverse=True)
        for idx in cand:
            new = unc & ~masks[idx]
            sub = 0
            dec = 0
            child_cand = 0
            w2 = w
            s2 = ssum
            mm = unc & masks[idx]
            if NODE_ASCENT:
                w2 = w[:]
                s2 = ssum[:]
                while mm:
                    l = mm & -mm
                    e = l.bit_length() - 1
                    sub += emask[e]
                    child_cand |= co[e]
                    if w2[e]:
                        dec += w2[e]
                        for s in cover_t[e]:
                            s2[s] -= w2[e]
                        w2[e] = 0
                    mm ^= l
            else:
                while mm:
                    l = mm & -mm
                    e = l.bit_length() - 1
                    sub += emask[e]
                    dec += w[e]
                    mm ^= l
            if dfs(new, budget - 1, gpacked - sub, w2, s2, dsum - dec, child_cand):
                return True
        if seen is None or budget > seen:
            memo[unc] = budget
        return False

    k = ub - 1
    while k >= 1:
        if dfs(full, k, gains0, w0, ssum0, dsum0, full if NODE_ASCENT else 0):
            ub = k
            k -= 1
        else:
            break
    return ub

def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    i = 1
    out = []
    for _ in range(data[0]):
        U, M = data[i], data[i + 1]
        i += 2
        masks = []
        for _ in range(M):
            k = data[i]
            i += 1
            m = 0
            for e in data[i:i + k]:
                m |= 1 << e
            i += k
            masks.append(m)
        out.append(str(solve(U, masks)))
    sys.stdout.write('\n'.join(out) + '\n')

if __name__ == '__main__':
    main()
