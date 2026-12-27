"""
market_risk_strategy.py - from the readings of the Market Risk model to a decision (27 December 2026).

No data are read and nothing is estimated here. Every function takes the readings of one close and gives back what follows from the
tested rules, so that each sentence on the site can be traced to a rule and each rule can be tested on its own:

  decide      the action of today, compared with the close before
  evidence    what speaks for and against holding protection
  triggers    what has to happen for the next step, with the reading of today
  choose      which instrument suits the action, and why

n (the readings): tactical, tier, alert, rally, brake (hedge sizes, 0 to 1), before (tactical size one close earlier), brakeBefore, H, Hbefore, W, wUS, wWorld, rsi, dd, rv21,
b200, vix, vix3m, vixRank, p21, base21, week21, held (sessions the tactical hedge is on), heldTier, heldAlert, average (200 days), rates, defensive (pressure, 0 to 1), rallyReady (its conditions held today), state, alertFires, corr, hyRank, other (the older models)
"""
HALF, FULL, WEAK_EXIT, WEAK_START, RSI_EXIT, LONGEST, ALERT_DAYS, CALM = 50, 70, .5, .4, 30, 63, 21, 15
PRESSED, EASED, BOUNCE = .65, .5, 40                                # the rally hedge of version 2.0
pc = lambda v, d=0: f"{v * 100:.{d}f}%".replace("-", "−")
num = lambda v, d=0: f"{v:.{d}f}".replace("-", "−")


def decide(n):
    """The first line that is true wins."""
    t, b, before = n["tactical"], n["brake"], n["before"]
    if t > before:
        return "OPEN" if before == 0 else "RAISE"
    if t < before:
        return "CLOSE" if t == 0 else "REDUCE"
    if t > 0:
        return "KEEP"
    if n["state"] == "Exhaustion":
        return "EXHAUSTED"
    if n["H"] >= HALF or n["rallyReady"]:
        return "PREPARE"
    if b >= .05:
        return "LESS"
    return "WATCH" if n["dd"] > -.10 and n["W"] >= WEAK_EXIT else "NONE"


def sizes(n):
    """How the hedge is split: the tactical part with futures, what the volatility brake asks beyond it out of stocks."""
    t, b = n["tactical"], n["brake"]
    cut = max(0., b - t) if b >= .05 else 0.
    return dict(futures=round(t, 3), cut=round(cut, 3), total=round(t + cut, 3), stocks=round(1 - t - cut, 3))


t_on = lambda n: n["before"] > 0 and n["tactical"] > 0


def pressing(n):
    """Which pressure is high, in words."""
    r, d = n["rates"] >= PRESSED, n["defensive"] >= PRESSED
    return "yields are rising fast and defensive sectors lead" if r and d else "yields are rising fast" if r else "defensive sectors lead" if d else "pressure from yields and defensive sectors has not eased enough"


def say(n):
    """Action, headline and reason in plain words."""
    code, s = decide(n), sizes(n)
    only = n["rally"] > 0 and max(n["tier"], n["alert"]) == 0             # the rally hedge alone
    who = f"The S&P 500 is below its 200-day average, it has bounced, and {pressing(n)}" if only else "The hedge was opened near the high and has not reached its end" if n["dd"] < -.07 and t_on(n) else "Few stocks and countries carry an index that is close to its high" if n["tier"] > 0 else "The index is near its high and moves together with gold and with the volatility indexes, which is unusual"
    fut, cut = pc(s["futures"]), pc(s["cut"])
    also = f" Swings are large as well: move a further {cut} of the stocks into Treasury bills or a 7 to 10 year Treasury fund." if s["futures"] > 0 and s["cut"] > .05 else ""
    head, why = {
        "OPEN": (f"Open a hedge of {fut} of your stocks", f"{who}. " + ("Most of these hedges lose a little. A few long falls pay for them." if only else "In this state protection has been close to free.")),
        "RAISE": (f"Raise the hedge from {pc(n['before'])} to {fut} of your stocks", f"{who}, and the Hedge Opportunity Score has now closed at {FULL} or more twice in a row."),
        "KEEP": (f"Keep the hedge at {fut} of your stocks", f"{who}. None of the conditions for closing the hedge is met."),
        "REDUCE": (f"Reduce the hedge from {pc(n['before'])} to {fut} of your stocks", "The signal behind the larger hedge has ended. The smaller one is still on."),
        "CLOSE": ("Close the hedge", "A condition for closing is met, and the tested rules end the hedge here."),
        "EXHAUSTED": ((f"Open no new hedge, hold {pc(s['stocks'])} of your usual stocks" if s["cut"] else "Open no new hedge") + ", prepare to buy", "Selling looks exhausted. Another fall is possible, but the average return from here was good and protection is expensive."),
        "PREPARE": ("Prepare a hedge, but wait for one more close", f"The S&P 500 is below its 200-day average, it has bounced, and {pressing(n)}. A second close like this opens a hedge of 50%." if n["H"] < HALF else f"The Hedge Opportunity Score closed at {num(n['H'])}. A second close in a row at {HALF} or more opens a hedge of 50%."),
        "LESS": (f"Hold {pc(s['stocks'])} of your usual stocks and buy no protection", f"The index swings at {num(n['rv21'])}% a year and the model starts to cut above {CALM}%. Options already charge for these swings, so holding less is the better protection."),
        "WATCH": ("Stay fully invested and watch how many stocks take part", "Market internals are weaker than usual, but not weak enough near the high to pay for protection."),
        "NONE": ("Stay fully invested, no hedge", "No trigger is active. In this state protection has cost money with every instrument we tested."),
    }[code]
    return dict(code=code, head=head, why=why + also, **s)


def evidence(n):
    """Facts that speak for and against holding protection now. Each has a threshold, facts between the two are left out."""
    yes, no, o = [], [], n.get("other") or {}

    def put(ok, name, text, used=True):
        if ok is not None:
            (yes if ok else no).append(dict(name=name, text=text, used=used))
    side = lambda v, hi, lo: True if v >= hi else False if v <= lo else None
    put(side(n["wUS"], .6, .4), "US market internals", f"Weaker than on {pc(n['wUS'])} of the days of the last five years, on average over five measures")
    put(side(n["wWorld"], .6, .4), "Markets abroad", f"Internals of 15 countries are weaker than on {pc(n['wWorld'])} of the days of the last five years")
    put(side(n["dd"], -.05, -.10), "Distance from the high", f"The index is {pc(-n['dd'], 1)} below its one-year high. Hedges on the score paid best within 3% and not at all beyond 10%")
    rel = n["p21"] / n["base21"]
    put(side(rel, 1.25, 1.1), "Chance of a 5% fall in one month", f"{pc(n['p21'])}, the usual figure is {pc(n['base21'])}")
    put(n["b200"] < 0, "200-day average", f"The index is {pc(abs(n['b200']), 1)} {'below' if n['b200'] < 0 else 'above'} its 200-day average. The rally hedge works only below it")
    put(side(n["rates"], PRESSED, EASED - .001), "Rates pressure", f"{num(n['rates'] * 100)} of 100. {'Yields are rising fast' if n['rates'] >= PRESSED else 'Yields are not rising fast'}")
    put(side(n["defensive"], PRESSED, EASED - .001), "Defensive pressure", f"{num(n['defensive'] * 100)} of 100. {'Investors prefer defensive sectors' if n['defensive'] >= PRESSED else 'Investors do not prefer defensive sectors'}")
    put(False if n["rsi"] < 40 else None, "Selling pressure", f"The 14-day RSI is {num(n['rsi'])}. Below 30 the selling is seen as exhausted")
    put(side(-n["vixRank"], -.4, -.7), "Price of options", f"The VIX is {num(n['vix'], 1)}, higher than on {pc(n['vixRank'])} of the days of the last five years", False)
    if n.get("vix3m"):
        put(n["vix"] > n["vix3m"], "Volatility curve", f"The VIX is {'above' if n['vix'] > n['vix3m'] else 'below'} its three-month version ({num(n['vix'], 1)} against {num(n['vix3m'], 1)}), a sign of {'stress' if n['vix'] > n['vix3m'] else 'calm'}", False)
    put(True if n["alertFires"] else False, "Correlation alert", "The alert fires today" if n["alertFires"] else "The alert is silent")
    if n["brake"] >= .05:
        put(True, "Size of the swings", f"{num(n['rv21'])}% a year over the last month, above the limit of {CALM}%")
    put(side(n["hyRank"], .7, .3), "Credit", f"The high-yield spread has {'widened' if n['hyRank'] >= .7 else 'narrowed'} over three months, more than on {pc(n['hyRank'] if n['hyRank'] >= .7 else 1 - n['hyRank'])} of the days of the last five years")
    if o.get("trendHealth") is not None:
        put(side(-o["trendHealth"], -55, -65), "Trend Health model", f"{num(o['trendHealth'])}% of its indicators are positive. At 55% or less the trend counts as broken", False)
    if o.get("vixyOn") is not None:
        put(bool(o["vixyOn"]), "VIXY model", "Its hedge signal is on" if o["vixyOn"] else "Its hedge signal is off", False)
    if o.get("buyDate") and o.get("buyDays") is not None and o["buyDays"] <= 21:
        put(False, "Buy the dip", f"It gave a buy signal {o['buyDays']} sessions ago", False)
    if o.get("thrust") is not None and o["thrust"] >= 3:
        put(False, "Breadth thrust", f"Its score is {o['thrust']} of 4, buyers are back in force", False)
    return dict(protect=yes, wait=no)


def triggers(n):
    """Every rule that can change the position, in the direction it would move it."""
    t, out, H = n["tactical"], [], n["H"]
    end = "Close this part of the hedge" if sum(n[k] > 0 for k in ("tier", "alert", "rally")) > 1 else "Close the hedge"
    push, gap = max(n["rates"], n["defensive"]), f"{pc(abs(n['b200']), 1)} {'below' if n['b200'] < 0 else 'above'}"

    def add(kind, rule, now, met, then, note=None):
        out.append(dict(kind=kind, rule=rule, now=now, met=met, then=then, note=note))
    run = lambda lv: 2 if min(H, n["Hbefore"]) >= lv else 1 if H >= lv else 0
    closes = lambda lv: f"{num(H)}, {'two closes' if run(lv) == 2 else 'one close' if run(lv) else 'none yet'}"
    if n["tier"] < .5:
        add("OPEN", f"Hedge Opportunity Score at {HALF} or more, two closes in a row", closes(HALF), run(HALF) == 2, "Open a hedge of 50%")
    if n["tier"] < 1:
        add("RAISE" if t > 0 else "OPEN", f"Hedge Opportunity Score at {FULL} or more, two closes in a row", closes(FULL), run(FULL) == 2, "Raise the hedge to 100%" if t > 0 else "Hedge 100%", None if t > 0 else "Only after a hedge is open")
    if n["alert"] == 0:
        add("OPEN", "Correlation alert within 3% of the high", f"{'Fires' if n['alertFires'] else 'Silent'}, {pc(-n['dd'], 1)} below", bool(n["alertFires"] and n["dd"] >= -.03), "Hedge 50% for 21 sessions", "Changes nothing while a hedge is already open" if t > 0 else None)
    if n["rally"] == 0:
        add("OPEN", f"Rally hedge: index below its 200-day average, RSI above {BOUNCE} and pressure at {PRESSED * 100:.0f} or more, two closes in a row", f"{gap}, pressure {num(push * 100)}{', one close' if n['rallyReady'] else ''}", False, "Hedge 50%", "Changes nothing while a hedge is already open" if t > 0 else None)
    if n["tier"] > 0:
        add("CLOSE", f"Market internals recover: weakness below {WEAK_EXIT:.2f}", num(n["W"], 2), n["W"] < WEAK_EXIT, end, "More stocks and countries take part again")
        add("CLOSE", f"{LONGEST} sessions have passed", f"Session {n['heldTier']}", n["heldTier"] >= LONGEST, end)
    if n["rally"] > 0:
        add("CLOSE", "The index closes above its 200-day average", gap, n["b200"] >= 0, end, "The rally has become a rise")
        add("CLOSE", f"Pressure from yields and defensive sectors falls below {EASED * 100:.0f}", num(push * 100), push < EASED, end)
    if t > 0:
        add("CLOSE", f"Selling is exhausted: RSI below {RSI_EXIT}", num(n["rsi"]), n["rsi"] < RSI_EXIT, "Close the hedge, look at Buy the dip", "The hedge has done its work")
    if n["alert"] > 0:
        add("CLOSE", f"{ALERT_DAYS} sessions after the correlation alert", f"Session {n['heldAlert']}", n["heldAlert"] >= ALERT_DAYS, end)
    add("CUT", f"Swings of the index above {CALM}% a year", f"{num(n['rv21'])}%", n["rv21"] > CALM, f"Hold {pc(1 - n['brake'])} of the usual stocks" if n["brake"] > t else f"Asks for {pc(n['brake'])}, already covered by the hedge" if n["brake"] >= .05 else "Hold less stock, in proportion")
    return out


def choose(n):
    """Status of each tested instrument for this close: now, instead (a sound alternative), or wait. The order is the order of preference."""
    s, on, dear = sizes(n), n["tactical"] > 0, n["vixRank"] >= .7
    size, out, only = s["futures"], [], n["rally"] > 0 and max(n["tier"], n["alert"]) == 0
    add = lambda key, status, hedge, why: out.append(dict(key=key, status=status, size=round(hedge, 3), why=why))
    if on:
        add("futures", "now", size, "The rally hedge was tested with futures only. Exact in size, and it gains from the first point the index falls" if only else "Best result of all instruments while a hedge signal was on. Exact in size, and it gains from the first point the index falls")
        add("cash", "instead", size, "The same protection without a futures account or margin. Selling may cost tax")
        add("spread", "instead", size, "Use it if a rally must not hurt: the premium is the most you can lose. " + ("Not tested with the rally hedge" if only else "Options are expensive now, so futures are clearly better" if dear else "Options are not expensive at the moment"))
        add("put", "instead", size, "Protects against a crash of any depth, but the premium is higher than for the spread" + (". Not tested with the rally hedge" if only else ", and options are expensive now" if dear else ""))
        add("inverse", "instead", size, "For small accounts and a few weeks at most. It drifts away from the index because it resets every day")
    if s["cut"]:
        add("treasuries", "now", s["cut"], "Swings are large, so the model holds less stock. Treasury bonds rose in most such periods, but not in 2022" if s["futures"] == 0 else "The swings ask for more than the hedge covers")
    if not on:
        no = "Selling is exhausted. Bought in this state it lost money on average" if n["state"] == "Exhaustion" else "No hedge signal. Bought in this state it lost money on average"
        for k in ("futures", "cash", "spread", "put", "inverse"):
            add(k, "wait", 0, no)
    if not s["cut"]:
        add("treasuries", "wait", 0, "The hedge already covers what the swings ask for" if n["brake"] >= .05 else "Swings are small, the model holds the usual stocks")
    add("vixy", "wait", 0, "Not chosen: a few spikes made all the profit, and outside a hedge signal it lost 5% to 8% a month")
    return out
