"""Generate one self-contained HTML page from actual models on generated arrays; no network or disk input."""
from html import escape
from datetime import datetime, timezone
from ..demo import example, local_request
from .demo import demo as signals_demo
def build_html():
    status, result=local_request("/v1/structure",example())
    if status != 200:raise RuntimeError("model rejected generated sample")
    symbols=result["symbols"]
    head="".join(f"<th scope='col'>{escape(s)}</th>" for s in symbols)
    rows=[]
    for symbol,line in zip(symbols,result["matrix"],strict=True):
        cells=[]
        for value in line:
            if value is None:cells.append("<td class='na'>not defined</td>");continue
            category="pos" if value>=0 else "neg"
            cells.append(f"<td class='{category}'>{value:+.3f}</td>")
        rows.append(f"<tr><th scope='row'>{escape(symbol)}</th>{''.join(cells)}</tr>")
    bars=signals_demo()["observations"]
    weights="".join("<tr><th scope='row'>"+escape(b["bar_open_utc"][11:16])+f"</th><td>{b['input_price']:.0f}</td><td>{b['input_units']:.0f}</td><td>{b['session_vwap']:.2f}</td></tr>" for b in bars)
    asof=datetime.fromtimestamp(result["as_of"]/1000,tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MarketLab | Two measured examples</title>
<style>body{{background:#fcfbf7;color:#172832;font:16px/1.48 system-ui,sans-serif;max-width:760px;margin:4vh auto;padding:0 18px}}h1{{font-size:clamp(34px,7vw,55px);line-height:1.04;margin:.25em 0}}h2{{margin:1.6em 0 .4em}}header p,footer{{color:#405866}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;margin:.9em 0}}td,th{{text-align:right;padding:.55em .3em;border-bottom:1px solid #bdcbd0}}th:first-child{{text-align:left}}td.pos{{color:#075746}}td.neg{{color:#8f3232}}td.na{{color:#596368}}small{{font-size:.77em;font-weight:650;letter-spacing:.08em}}@media(max-width:440px){{body{{font-size:14px}}td,th{{padding:.5em .17em}}}}</style>
<main><header><small>MARKETLAB / GENERATED EXAMPLES</small><h1>What the models measured</h1><p>Every price and volume on this page is generated in memory. There is no live feed, account, or investment recommendation.</p></header>
<section><h2>Cross-asset structure</h2><p>{result['observations']} completed hourly intervals. The {result['evidence']['pairwise_pairs']} available pairs are measured on a common UTC grid. <code>BTCUSDT</code> is an input label, not a quotation.</p>
<table><caption>Correlation of hourly returns</caption><thead><tr><th>Instrument</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>
<p>Blocked future observations are not used. Synthetic cutoff: <time>{asof}</time>.</p></section>
<section><h2>When a session resets</h2><p>A different generated example crosses midnight UTC. The first quote belongs to Sunday. The Monday prices of 14 and 18 carry unequal weights, so the final average is 15.</p><table><caption>Session volume-weighted price</caption><thead><tr><th>Time UTC</th><th>Input price</th><th>Volume</th><th>Session VWAP</th></tr></thead><tbody>{weights}</tbody></table></section>
<footer>These examples test what the software computes, not whether a strategy makes money.</footer></main></html>"""
if __name__=="__main__":print(build_html())
