"""Offline smoke test -- verifies the FinSight plumbing WITHOUT calling the LLM.

Run this first to confirm the data loads, tools compose, and the sandbox blocks
dangerous code, before spending any OpenAI API calls.

    python smoke_test.py
"""

from finsight import load_all
from finsight.agent.environment import Environment


def main() -> None:
    print("Loading data...")
    tables = load_all("data")
    env = Environment(tables)
    print(env.state_summary())
    print()

    checks: list[tuple[str, bool]] = []

    # 1. Tool composition inside the sandbox.
    out = env.execute(
        """
prices = get_table('prices')
xom = filter_rows(prices, 'Ticker', '==', 'XOM').data
v = volatility(xom, ticker='XOM')
d = max_drawdown(xom, ticker='XOM')
s = sharpe_ratio(xom, ticker='XOM', risk_free_rate=0.04)
result = {'vol': v.meta, 'dd': d.meta, 'sharpe': s.meta}
"""
    )
    checks.append(("tool composition runs", out["success"]))
    if out["success"]:
        print("  metrics:", out["result"])

    # 2. Multi-ticker finance: correlation + normalized comparison.
    out = env.execute(
        """
p = get_table('prices')
c = correlation(p, 'XOM', 'XEL')
n = compare_normalized(p, ['XOM','XEL','ZTS'])
result = {'corr': c.data, 'best': n.meta['finals']}
"""
    )
    checks.append(("multi-ticker finance runs", out["success"]))
    if out["success"]:
        print("  ", out["result"])

    # 3. Join prices + sectors, then group volatility by sector-ish (spot check join).
    out = env.execute(
        """
p = get_table('prices')
s = get_table('sectors')
j = join(p, s, on='Ticker').data
result = sorted(j['Sector'].unique().tolist())
"""
    )
    checks.append(("join prices+sectors runs", out["success"]))
    if out["success"]:
        print("  sectors:", out["result"])

    # 4. Security: imports blocked.
    out = env.execute("import os\nresult = 1")
    checks.append(("blocks 'import os'", not out["success"]))

    # 5. Security: open() blocked.
    out = env.execute('result = open("/etc/passwd").read()')
    checks.append(("blocks open()", not out["success"]))

    # 6. Security: dunder escape blocked.
    out = env.execute("result = ().__class__.__bases__")
    checks.append(("blocks dunder attribute", not out["success"]))

    print("\nResults:")
    all_ok = True
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        all_ok = all_ok and ok
    print("\n" + ("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED"))


if __name__ == "__main__":
    main()
