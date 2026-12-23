"""python3 build.py prices.json holdings.json prev_data.json out_data.json YYYY-MM-DD
prices.json / holdings.json = get_values results as saved. prev_data.json may be "-".
Output holds percentages only: no dollar amounts, share counts or accounts."""
import sys, json, re
import numpy as np
from datetime import date, timedelta

prices, holds, prev, out, today = sys.argv[1:6]
V = json.load(open(prices))['values']
R = json.load(open(holds))['values']
P = None if prev == '-' else json.load(open(prev))
D = date.fromisoformat(today)

def both_closed(d):
    """Weekends and the holidays when New York and Toronto are both closed."""
    if d.weekday() > 4: return True
    y = d.year; a = y % 19; b, c = divmod(y, 100); e, f = divmod(b, 4); g = (8 * b + 13) // 25
    h = (19 * a + b - e - g + 15) % 30; i, k = divmod(c, 4); l = (32 + 2 * f + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451; mo, da = divmod(h + l - 7 * m + 114, 31)
    if d == date(y, mo, da + 1) - timedelta(2): return True                       # Good Friday
    if d.weekday() == 0 and (d.month, (d.day - 1) // 7) in ((2, 2), (9, 0)): return True  # Presidents/Family Day, Labour Day
    if (d.month, d.day) in ((1, 1), (12, 25)): return True
    return d.weekday() == 0 and (d.month, d.day) in ((1, 2), (12, 26))            # observed when the day fell on Sunday

if both_closed(D):
    print('MARKETS CLOSED: nothing written'); sys.exit(3)
num = lambda s: float(re.sub(r'[^0-9.\-]', '', s))

def series(t):
    for c, h in enumerate(V[0]):
        if h.split(':')[-1] == t:
            r = [x[c] for x in V[2:] if len(x) > c and re.match(r'^[\d,.]+$', x[c] or '')]
            return np.array([float(x.replace(',', '')) for x in r])
    return None

def km(t, ev, q):
    """Kaplan-Meier time (months of 21 trading days) by which a share q had risen enough."""
    s = 1.0
    for x in np.unique(t[ev]):
        s *= 1 - ((t == x) & ev).sum() / (t >= x).sum()
        if 1 - s >= q - 1e-12:
            return x / 21
    return None

def km_curve(t, ev, months):
    """Share that had risen enough by the end of each month 0..months, in percent."""
    s, out, u, k = 1.0, [], np.unique(t[ev]), 0
    for m in range(months + 1):
        while k < len(u) and u[k] <= m * 21:
            x = u[k]; s *= 1 - ((t == x) & ev).sum() / (t >= x).sum(); k += 1
        out.append(100 * (1 - s))
    return np.array(out)

def estimate(p, g):
    """Worse of two readings: every day in the history, and days about as far below the peak as now."""
    n = len(p); t = np.empty(n, int); ev = np.zeros(n, bool)
    for i in range(n):
        w = np.nonzero(p[i+1:] >= p[i] * g)[0]
        if len(w): t[i] = w[0] + 1; ev[i] = True
        else: t[i] = n - 1 - i
    top = np.maximum.accumulate(p); dd = p / top - 1; cur = dd[-1]
    ok = t > 0; idx = np.arange(n)
    groups = [ok]
    near = ok & (np.abs(dd - cur) <= max(.03, abs(cur) * .2))
    cases = len(np.unique(top[near]))
    if near.sum() >= 100: groups.append(near)
    def worst(q):
        v = [km(t[m], ev[m], q) for m in groups]
        return None if any(x is None for x in v) else round(max(v), 1)
    p12 = []
    for m in groups:
        m = m & (idx < n - 252)
        if m.sum() >= 100: p12.append((ev[m] & (t[m] <= 252)).mean())
    # Lowest close within a year of each day, against that day's price. Similar days only when there are enough separate drops.
    low = np.array([p[i:i+253].min() / p[i] - 1 for i in range(n - 252)])
    use = near[:n-252] if cases >= 3 and near[:n-252].sum() >= 100 else ok[:n-252]
    # After first reaching the needed price, was there a close below it again within 63 trading days?
    dip = [p[j+1:j+64].min() < p[i] * g for i in range(n) if ev[i] for j in [i + t[i]] if j + 63 < n]
    extra = dict(drop50=round(100 * float(np.median(low[use]))), drop20=round(100 * float(np.quantile(low[use], .2))),
                 redip=round(100 * float(np.mean(dip))) if len(dip) >= 100 else None)
    m80 = worst(.8)
    span = 60 if m80 is not None and m80 <= 60 else 120
    curve = np.min([km_curve(t[m], ev[m], span) for m in groups], axis=0)
    return dict(**extra, curve=[round(float(x), 1) for x in curve], m50=worst(.5), m80=m80, p12=round(100 * min(p12)) if p12 else None,
                dd=round(100 * cur, 1), cases=cases, years=round(n / 252, 1))

rows = []
for r in R[1:]:
    if not r or not r[0] or r[0] == 'TOTAL' or len(r) < 8: continue
    mv, inv = num(r[4]), num(r[5])
    if mv <= 0 or inv <= 0: continue
    rows.append((r[0], r[2], mv, inv))
assert rows, 'no holdings read'

# A second run on the same day compares with the day before, not with the first run.
base = (P.get('base') if P['asOf'] == today else None) or dict(returns=P['returns'], since={x['t']: x['since'] for x in P['list']}) if P else None
old = base['since'] if base else {}
before = base['returns'] if base else {}
lst, returns = [], {}
for t, name, mv, inv in rows:
    ret = round(100 * (mv / inv - 1), 2); returns[t] = ret
    if mv >= inv: continue
    e = dict(t=t, name=name, ret=ret, need=round(100 * (inv / mv - 1), 1),
             since=old[t] if t in old else today, last=before.get(t))
    p = series(t)
    if p is not None and len(p) >= 750: e.update(estimate(p, inv / mv))
    else: e.update(drop50=None, drop20=None, redip=None, curve=None, m50=None, m80=None, p12=None, dd=None, cases=0, years=0)
    lst.append(e)
lst.sort(key=lambda e: e['ret'])
now = {e['t'] for e in lst}
chg = dict(d=today, added=sorted(now - set(old)) if P else [],
           recovered=sorted(t for t in set(old) - now if t in returns),
           sold=sorted(t for t in set(old) - now if t not in returns))
log = [x for x in (P['log'] if P else []) if x['d'] != today]
if chg['added'] or chg['recovered'] or chg['sold']: log.insert(0, chg)   # only days with a change are logged
nxt = D + timedelta(1)
while both_closed(nxt): nxt += timedelta(1)
near = sorted([dict(t=t, name=n, ret=returns[t]) for t, n, *_ in rows if 0 <= returns[t] < 5 and t not in now], key=lambda x: x['ret'])
json.dump(dict(asOf=today, next=nxt.isoformat(), total=len(rows), list=lst, near=near, returns=returns,
               start=P.get('start', P['asOf']) if P else today, today=chg, base=base, log=log[:250]),
          open(out, 'w'), ensure_ascii=False)
for e in lst: print(e['t'], e['ret'], e['need'], e['p12'], e['m50'], e['m80'], e['cases'])
print('near', near); print('today', chg, 'next', nxt)
