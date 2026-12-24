# Gilbert generalized-Hilbert curve, exact port of abetusk/jakubcerveny (BSD-2-Clause)
def sgn(x):
    return -1 if x < 0 else (1 if x > 0 else 0)

def gilbert_d2xy(idx, w, h):
    if w >= h:
        return gilbert_d2xy_r(idx, 0, 0, 0, w, 0, 0, h)
    return gilbert_d2xy_r(idx, 0, 0, 0, 0, h, w, 0)

def gilbert_d2xy_r(dst_idx, cur_idx, x, y, ax, ay, bx, by):
    w = abs(ax + ay); h = abs(bx + by)
    dax, day = sgn(ax), sgn(ay)
    dbx, dby = sgn(bx), sgn(by)
    di = dst_idx - cur_idx
    if h == 1: return (x + dax*di, y + day*di)
    if w == 1: return (x + dbx*di, y + dby*di)
    ax2, ay2 = ax//2, ay//2
    bx2, by2 = bx//2, by//2
    w2 = abs(ax2 + ay2); h2 = abs(bx2 + by2)
    if 2*w > 3*h:
        if (w2 % 2) and (w > 2):
            ax2, ay2 = ax2 + dax, ay2 + day
        nxt_idx = cur_idx + abs((ax2 + ay2)*(bx + by))
        if (cur_idx <= dst_idx) and (dst_idx < nxt_idx):
            return gilbert_d2xy_r(dst_idx, cur_idx, x, y, ax2, ay2, bx, by)
        cur_idx = nxt_idx
        return gilbert_d2xy_r(dst_idx, cur_idx, x+ax2, y+ay2, ax-ax2, ay-ay2, bx, by)
    if (h2 % 2) and (h > 2):
        bx2, by2 = bx2 + dbx, by2 + dby
    nxt_idx = cur_idx + abs((bx2 + by2)*(ax2 + ay2))
    if (cur_idx <= dst_idx) and (dst_idx < nxt_idx):
        return gilbert_d2xy_r(dst_idx, cur_idx, x, y, bx2, by2, ax2, ay2)
    cur_idx = nxt_idx
    nxt_idx = cur_idx + abs((ax + ay)*((bx - bx2) + (by - by2)))
    if (cur_idx <= dst_idx) and (dst_idx < nxt_idx):
        return gilbert_d2xy_r(dst_idx, cur_idx, x+bx2, y+by2, ax, ay, bx-bx2, by-by2)
    cur_idx = nxt_idx
    return gilbert_d2xy_r(dst_idx, cur_idx,
        x+(ax-dax)+(bx2-dbx), y+(ay-day)+(by2-dby),
        -bx2, -by2, -(ax-ax2), -(ay-ay2))

# ordering function factory: returns ix(x,y) -> chain position, lattice coords (x in [0,Lx), y in [0,Ly))
def make_gilbert(Lx, Ly):
    tbl = {}
    for idx in range(Lx*Ly):
        cx, cy = gilbert_d2xy(idx, Lx, Ly)
        tbl[(cx, cy)] = idx
    return lambda x, y: tbl[(x, y)]

if __name__ == '__main__':
    import statistics, sys
    # validate permutation + locality vs alternatives
    sys.path.insert(0, '/tmp/b2tj')
    def stats(fn, Lx, Ly, label):
        vals = [fn(x, y) for x in range(Lx) for y in range(Ly)]
        ok = sorted(vals) == list(range(Lx*Ly))
        if not ok:
            print(f"{label}: NOT A PERMUTATION"); return
        # continuity: consecutive chain positions adjacent on lattice?
        pos2coord = {}
        for x in range(Lx):
            for y in range(Ly): pos2coord[fn(x,y)] = (x,y)
        maxstep = 0; nadj = 0
        for k in range(Lx*Ly-1):
            x1,y1 = pos2coord[k]; x2,y2 = pos2coord[k+1]
            dd = abs(x1-x2)+abs(y1-y2); maxstep = max(maxstep, dd)
            if dd == 1: nadj += 1
        bonds = []
        for x in range(Lx):
            for y in range(Ly):
                for a,b in ((1,0),(0,1)):
                    if x+a<Lx and y+b<Ly: bonds.append(abs(fn(x,y)-fn(x+a,y+b)))
        frac1 = sum(1 for d in bonds if d==1)/len(bonds)
        print(f"{label}: perm OK | path-contiguity adj {nadj}/{Lx*Ly-1} maxstep {maxstep} | bonds frac1 {frac1:.2f} mean {statistics.mean(bonds):.2f} max {max(bonds)}")
    for (Lx,Ly) in [(6,8),(8,10),(8,12),(12,12),(8,8)]:
        stats(make_gilbert(Lx,Ly), Lx, Ly, f"gilbert {Lx}x{Ly}")
