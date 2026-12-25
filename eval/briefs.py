"""Har module ka ek saada brief (non-technical manager ke liye) + REPORT.pdf."""
from pathlib import Path


def briefs(R):
    r, q, s, c, sc = R["rules"], R["query_matching"], R["streams"], R["clustering"], R["scale_clustering"]
    best = max((x for x in R["recommenders"] if x["exclude_seen"]), key=lambda x: x["precision@10"])
    base = next(x for x in R["recommenders"] if x["exclude_seen"] and x["model"] == "most_popular")
    top = r["top_rules"][0] if r["top_rules"] else None
    combo = f"{' + '.join(top['antecedent'] + top['consequent'])} (lift {top['lift']})" if top else "none found"
    big = max(c["segments"], key=lambda x: x["size"])
    return {
        "M1 Data layer": f"Data was split into replicated chunks. Counts match Pandas: {R['m1']['counts_match_pandas']}. Job survived a lost server: {R['m1']['recovered_after_server_failure']}.",
        "M2 Chance filter": f"{r['rules_before']} rules passed the basic thresholds; {r['rules_after_bonferroni']} remain after removing likely coincidences. Act only on these.",
        "M3 Combos": f"Strongest combo candidate: {combo}. Test it as a deal before rolling it out.",
        "M4 Item matching": f"Misspelled item names were matched correctly {q['shingle_with_aliases']:.0%} of the time, against {q['exact_match_baseline']:.0%} for exact matching.",
        "M5 Live orders": f"A sample of {s['reservoir_size']} orders tracks top-item frequency within {s['top20_mean_relative_error']:.0%} on average.",
        "M6 Segments": f"{c['chosen_k']} customer groups. The largest ({big['size']} users) buys mostly {', '.join(big['top_departments'])}. Target it first. BFR error {sc['bfr']['sse']} vs k-means {sc['kmeans_sse']}.",
        "M7 Central items": f"Items most central in cart sequences: {', '.join(R['pagerank_top'][:5])}. Keep them visible.",
        "M8 Suggestions": f"Best new-item recommender: {best['model']} (precision@10 {best['precision@10']}, popularity baseline {base['precision@10']}).",
        "M9 Assistant": "Customers can order in English or Roman Urdu. Prices come only from the menu file, so keep it up to date.",
    }


def write_briefs(R, res: Path):
    out = res / "briefs"; out.mkdir(exist_ok=True)
    B = briefs(R)
    for k, v in B.items():
        (out / f"{k.split()[0]}.md").write_text(f"# {k}\n\n{v}\n")
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Preformatted, Spacer
    except ImportError:
        return
    from xml.sax.saxutils import escape
    import textwrap
    st = getSampleStyleSheet()
    flow = []
    for line in (res / "REPORT.md").read_text().split("\n"):
        if line.startswith("#"):
            flow.append(Paragraph(escape(line.lstrip("# ")), st["Heading2"]))
        elif line.startswith("|"):
            if set(line) <= set("|-"):
                continue
            flow.append(Preformatted("\n".join(textwrap.wrap(line.strip("|"), 105)), st["Code"]))
        elif line:
            flow.append(Paragraph(escape(line), st["BodyText"]))
    flow.append(Spacer(1, 12)); flow.append(Paragraph("Decision briefs", st["Heading2"]))
    for k, v in B.items():
        flow.append(Paragraph(f"<b>{escape(k)}.</b> {escape(v)}", st["BodyText"]))
    SimpleDocTemplate(str(res / "REPORT.pdf"), pagesize=A4).build(flow)
