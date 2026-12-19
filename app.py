"""Executive news digest: the prototype app.

Reads data/digest.json, which pipeline.py writes. The app never calls a model, so it costs nothing per visit.
Run locally with:  streamlit run app.py
"""
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import streamlit as st

DIGEST = Path(os.environ.get("DIGEST_PATH", Path(__file__).resolve().parent / "data" / "digest.json"))
IST = timezone(timedelta(hours=5, minutes=30))

st.set_page_config(page_title="Executive news digest", layout="wide")


def esc(text):
    """Stop $ amounts in headlines from being read as maths by Streamlit's markdown."""
    return (text or "").replace("$", "\\$")


def ist(stamp, fmt="%d %b, %H:%M IST"):
    return datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).astimezone(IST).strftime(fmt)


@st.cache_data
def load(path, mtime):
    return json.loads(Path(path).read_text(encoding="utf-8"))


if not DIGEST.exists():
    st.title("Executive news digest")
    st.info("No digest yet. Run pipeline.py, then add data/digest.json to the repo.")
    st.stop()

digest = load(str(DIGEST), DIGEST.stat().st_mtime)
run, stories, personas = digest["run"], digest["stories"], digest["personas"]
st.session_state.setdefault("feedback", {})
st.session_state.setdefault("missing", [])

# ---- Sidebar: who is reading, and how --------------------------------------------
with st.sidebar:
    st.header("Your digest")
    persona_id = st.selectbox("Executive", list(personas), format_func=lambda p: personas[p]["name"])
    persona = personas[persona_id]
    view = st.radio("View", ["Full digest", "30-second view"], horizontal=True)

    pool = [stories[r["story_id"]] for r in persona["top"]]
    topics = sorted({s["tags"]["topic"] for s in pool})
    regions = sorted({s["tags"]["region"] for s in pool})
    companies = sorted({c for s in pool for c in s["tags"]["companies"]})
    st.subheader("Filters")
    f_topic = st.multiselect("Topic", topics)
    f_region = st.multiselect("Region", regions)
    f_company = st.multiselect("Company", companies)
    f_sentiment = st.multiselect("Sentiment", ["positive", "neutral", "negative"])

    st.divider()
    st.caption(f"News up to {ist(run['cutoff_utc'])}")
    st.caption(f"{run['articles_in']:,} articles from {len(run['portals'])} portals, "
               f"{run['stories']:,} stories, cost ${run['cost_usd']:.2f}")
    if run["mock"]:
        st.warning("Mock run: summaries are placeholders, no model was called.")


def keep(s):
    t = s["tags"]
    return ((not f_topic or t["topic"] in f_topic) and (not f_region or t["region"] in f_region)
            and (not f_company or any(c in f_company for c in t["companies"]))
            and (not f_sentiment or t["sentiment"] in f_sentiment))


def badges(s):
    parts = [f"{s['n_outlets']} outlet{'s' if s['n_outlets'] != 1 else ''}"]
    if s["tier1"]:
        parts.append("Tier-1 source")
    checked = [b for b in s["bullets"] if b["supported"] is not None]
    unsupported = [b for b in checked if not b["supported"]]
    if checked and not unsupported:
        parts.append(":green[Verified against sources]")
    elif unsupported:
        parts.append(f":orange[{len(unsupported)} bullet{'s' if len(unsupported) > 1 else ''} not verified]")
    if s["sources_disagree"]:
        parts.append(":red[Sources disagree]")
    return " · ".join(parts)


def mailto(s):
    body = f"{s['headline']}\n\n" + "\n".join(f"- {b['text']}" for b in s["bullets"])
    body += "\n\nSources:\n" + "\n".join(f"{src['portal']}: {src['url']}" for src in s["sources"][:3])
    return f"mailto:?subject={quote('FYI: ' + s['headline'])}&body={quote(body)}"


def story_card(rank_row, label=None):
    s = stories[rank_row["story_id"]]
    with st.container(border=True):
        if label:
            st.caption(label)
        st.markdown(f"#### {esc(s['headline'])}")
        st.caption(badges(s))
        for b in s["bullets"]:
            refs = "".join(f"[{n}]" for n in b["sources"])
            flag = " :orange[(not verified)]" if b["supported"] is False else ""
            st.markdown(f"- {esc(b['text'])} <sub>{refs}</sub>{flag}", unsafe_allow_html=True)
        why_you = rank_row.get("why_it_matters_for_you") or s["why_it_matters"]
        if why_you:
            st.markdown(f"**Why it matters for you:** {esc(why_you)}")
        if s["sources_disagree"] and s["disagreement_note"]:
            st.markdown(f":red[**Sources disagree:**] {esc(s['disagreement_note'])}")
        st.caption(f"Why this is here: {rank_row['why_ranked']}")
        with st.expander(f"Sources ({len(s['sources'])})"):
            for src in s["sources"]:
                tier = "tier 1" if src["tier"] == 1 else "tier 2"
                st.markdown(f"[{src['n']}] **{src['portal']}** ({tier}, {ist(src['published_utc'])}): "
                            f"[{esc(src['title'])}]({src['url']})")
        c1, c2 = st.columns([1, 3])
        with c1:
            vote = st.feedback("thumbs", key=f"fb_{persona_id}_{s['id']}")
            if vote is not None:
                st.session_state.feedback[f"{persona_id}:{s['id']}"] = "useful" if vote == 1 else "not useful"
        with c2:
            st.markdown(f"[Forward to my team]({mailto(s)})")


tab_digest, tab_email, tab_how = st.tabs(["Digest", "Email preview", "How it works"])

# ---- Digest -----------------------------------------------------------------------
with tab_digest:
    st.title(f"Good morning: {persona['name']}")
    shown = [r for r in persona["top"] if keep(stories[r["story_id"]])]
    st.caption(f"{len(shown)} {'story that matters' if len(shown) == 1 else 'stories that matter'} to you, "
               f"from {run['articles_in']:,} articles "
               f"published up to {ist(run['cutoff_utc'])}")

    if view == "30-second view":
        for i, r in enumerate(shown[:5], 1):
            s = stories[r["story_id"]]
            line = r.get("why_it_matters_for_you") or s["why_it_matters"]
            st.markdown(f"**{i}. {esc(s['headline'])}**  \n{esc(line)}")
        st.caption("Switch to Full digest for bullets, sources and verification.")
    else:
        if not shown:
            st.info("No stories match these filters.")
        for r in shown:
            story_card(r)
        if persona["beyond"] and not (f_topic or f_region or f_company or f_sentiment):
            story_card(persona["beyond"], label="Beyond your watchlist: the day's biggest story outside your topics")

        with st.expander("More stories (headlines only)"):
            for r in persona["more"]:
                s = stories[r["story_id"]]
                src = s["sources"][0]
                st.markdown(f"- [{esc(s['headline'])}]({src['url']}) · {src['portal']} · {s['n_outlets']} outlets")

    st.divider()
    with st.form("missing_form", clear_on_submit=True):
        text = st.text_input("Did we miss a story you needed? Tell us.")
        if st.form_submit_button("Report missing story") and text.strip():
            st.session_state.missing.append({"persona": persona_id, "story": text.strip()})
            st.success("Thanks. Missing-story reports feed the recall metric.")

# ---- Email preview ---------------------------------------------------------------
with tab_email:
    st.caption("The same digest as it would arrive by email at 07:00 IST.")
    with st.container(border=True):
        st.markdown(f"**Subject:** Your briefing for {ist(run['cutoff_utc'], '%d %b %Y')}: "
                    f"{len(persona['top'])} stories")
        st.markdown(f"Good morning. Here is what matters to you today, "
                    f"from {run['articles_in']:,} articles across {len(run['portals'])} portals.")
        for i, r in enumerate(persona["top"], 1):
            s = stories[r["story_id"]]
            line = r.get("why_it_matters_for_you") or s["why_it_matters"]
            st.markdown(f"**{i}. [{esc(s['headline'])}]({s['sources'][0]['url']})**  \n{esc(line)}")
        st.caption("Open the full digest for bullets, sources and verification.")

# ---- How it works ------------------------------------------------------------------
with tab_how:
    st.subheader("How 1,000+ articles become 10 stories")
    cols = st.columns(4)
    cols[0].metric("Articles in", f"{run['articles_in']:,}")
    cols[1].metric("After dedupe", f"{run['after_dedupe']:,}")
    cols[2].metric("Stories", f"{run['stories']:,}", help="Articles about the same event grouped together")
    cols[3].metric("Summarized", run["summarized"])
    cols = st.columns(4)
    cols[0].metric("Stories with 2+ outlets", run["multi_outlet_stories"])
    cols[1].metric("Bullets flagged", run["bullets_flagged"], help="Bullets the verify step could not match to a source")
    cols[2].metric("Run cost" + (" (estimate)" if run["cost_is_estimate"] else ""), f"${run['cost_usd']:.2f}")
    cols[3].metric("Run time", f"{run['seconds']} s")

    st.markdown(
        "1. **Ingest:** RSS feeds from 15 portals, polled hourly; full text extracted\n"
        "2. **Dedupe:** repeated headlines removed\n"
        f"3. **Cluster:** articles about one event grouped ({run['models']['embed']})\n"
        f"4. **Tag:** topic, companies, region, sentiment ({run['models']['tag']})\n"
        "5. **Rank:** watchlist match, outlet count, recency, source tier; the reason is shown on every card\n"
        f"6. **Summarize:** 3 cited bullets and why it matters ({run['models']['summary']})\n"
        f"7. **Verify:** each bullet checked against its cited articles ({run['models']['tag']})\n"
        "8. **Deliver:** this app and the email digest")

    left, right = st.columns(2)
    with left:
        st.markdown("**Articles by portal**")
        st.bar_chart(pd.Series(run["articles_by_portal"], name="articles"), horizontal=True)
    with right:
        st.markdown("**Stories by topic**")
        st.bar_chart(pd.Series(run["topics"], name="stories"), horizontal=True)
    st.markdown("**Cost of this run by model**")
    st.dataframe(pd.DataFrame(run["cost"]), hide_index=True, width="stretch")

    st.markdown("**Feedback this session**")
    fb = st.session_state.feedback
    st.write(f"{sum(v == 'useful' for v in fb.values())} useful, {sum(v == 'not useful' for v in fb.values())} "
             f"not useful, {len(st.session_state.missing)} missing-story reports")
    st.download_button("Download feedback (JSON)", json.dumps({"votes": fb, "missing": st.session_state.missing}, indent=1),
                       file_name="feedback.json", mime="application/json")
