"""Review UI:  streamlit run app.py

Nothing is published automatically. A human approves each post here, and every
grounding flag the pipeline raised is shown next to the slides.
"""

from pathlib import Path

import streamlit as st

from ai_radar.config import ROOT, Settings
from ai_radar.daily import run_daily
from ai_radar.db import Store
from ai_radar.graph import run_pipeline
from ai_radar.llm import LLMError, make_llm
from ai_radar.render import render_post

st.set_page_config(page_title="AI Radar: review", page_icon="📡", layout="wide")

settings = Settings.from_env()
store = Store(settings.db_path)

BADGE = {"draft": "🟦 draft", "flagged": "🟧 flagged", "approved": "🟩 approved", "rejected": "⬛ rejected",
         "expired": "⬜ expired",
         "queued": "🟩 queued", "publishing": "🟩 publishing", "published": "🟣 published", "failed": "🟥 failed"}

# ---- sidebar: run + pick a post ---------------------------------------------------------------
with st.sidebar:
    st.title("📡 AI Radar")
    if st.button("Make today's posts", type="primary", use_container_width=True):
        try:
            with st.spinner(f"Finding and writing up to {settings.posts_per_day} posts..."):
                daily = run_daily(settings, store, make_llm(settings),
                                  fixture=str(ROOT / "data/fixtures/daily_items.json")
                                  if settings.provider == "mock" else None)
            if not daily["results"]:
                st.info("Today's posts are already made. Reject one and press again to replace it.")
            for slot, result in daily["results"].items():
                (st.success if result.get("post_id") else st.info)(f"{slot}: {result.get('message')}")
                for name, err in (result.get("feed_errors") or {}).items():
                    st.warning(f"Feed failed: {name} ({err})")
                if result.get("post_id"):
                    st.session_state["selected"] = result["post_id"]
        except LLMError as exc:
            st.error(str(exc))
    if settings.provider == "mock":
        st.warning(settings.demo_warning())
    with st.expander("Run the pipeline", expanded=not store.list_posts()):
        provider = st.selectbox("LLM provider", ["mock", "gemini", "ollama"],
                                index=["mock", "gemini", "ollama"].index(settings.provider)
                                if settings.provider in ("mock", "gemini", "ollama") else 0)
        mode = st.selectbox("Post type", ["auto", "launch", "comparison"])
        demo = st.checkbox("Use offline demo data", value=(provider == "mock"))
        if st.button("Run now", use_container_width=True):
            try:
                run_settings = Settings.from_env(provider=provider)
                with st.spinner("Ingesting, triaging, drafting, checking, rendering..."):
                    result = run_pipeline(
                        run_settings, store, make_llm(run_settings), mode=mode,
                        fixture=str(ROOT / "data/fixtures/sample_items.json") if demo else None)
                st.success(result.get("message", "Done")) if result.get("post_id") else st.info(result.get("message"))
                for name, err in (result.get("feed_errors") or {}).items():
                    st.warning(f"Feed failed: {name} ({err})")
                if result.get("post_id"):
                    st.session_state["selected"] = result["post_id"]
            except LLMError as exc:
                st.error(str(exc))

    statuses = st.multiselect("Show", list(BADGE), default=["draft", "flagged", "approved"])
    posts = [p for p in store.list_posts() if p["status"] in statuses]
    st.caption(f"{len(posts)} post(s)")
    ids = [p["id"] for p in posts]
    if ids:
        current = st.session_state.get("selected", ids[0])
        selected = st.radio(
            "Posts", ids, index=ids.index(current) if current in ids else 0, label_visibility="collapsed",
            format_func=lambda i: next(f"#{p['id']} · {BADGE[p['status']]} · {p['headline'][:34]}" for p in posts if p["id"] == i))
        st.session_state["selected"] = selected
    else:
        selected = None

# ---- main panel ------------------------------------------------------------------------------
if selected is None:
    st.header("No posts yet")
    st.write("Open **Run the pipeline** in the sidebar. The mock provider with demo data needs no API key.")
    st.stop()

rec = store.get_post(selected)
post = rec["post"]
st.subheader(post.headline)
st.caption(f"Post #{rec['id']} · {post.kind} · {BADGE[rec['status']]} · created {rec['created_at']}")

if rec["flags"]:
    st.warning(f"{len(rec['flags'])} grounding flag(s) need a look before approving:")
    for f in rec["flags"]:
        st.markdown(f"- **{f['code']}**: {f['message']}")
else:
    st.success("Grounding check passed: every figure in the post appears in the sources. Still read the claims against them.")

images = sorted(Path(rec["out_dir"]).glob("slide_*.png"))
if images:
    cols = st.columns(4)
    for n, img in enumerate(images):
        cols[n % 4].image(str(img), caption=f"Slide {n + 1}", use_container_width=True)
else:
    st.info("Slide images are missing on disk. Use Save and re-render below.")

left, right = st.columns([3, 2])
with left:
    st.markdown("##### Caption")
    caption = st.text_area("Caption", post.caption, height=170, label_visibility="collapsed", key=f"cap{selected}")
    tags = st.text_input("Hashtags", " ".join(post.hashtags), key=f"tags{selected}")
    if st.button("Save edits and re-render"):
        post.caption = caption
        post.hashtags = [t for t in tags.split() if t]
        store.update_post(selected, post)
        items = store.get_items(post.all_source_ids())
        render_post(post, items, rec["out_dir"], brand=settings.brand_name, handle=settings.brand_handle,
                    date_str=rec["created_at"][:10])
        st.rerun()
with right:
    st.markdown("##### Sources")
    for it in store.get_items(post.all_source_ids()).values():
        st.markdown(f"- [{it.title}]({it.url}) · {it.source}")

st.divider()
a, b, c, _ = st.columns([1, 1, 1, 4])
if a.button("✅ Approve", type="primary"):
    store.set_status(selected, "approved")
    st.rerun()
if b.button("🗑 Reject"):
    store.set_status(selected, "rejected")
    st.rerun()
if c.button("↩ Back to draft"):
    store.set_status(selected, "flagged" if rec["flags"] else "draft")
    st.rerun()
st.caption(f"Files: `{rec['out_dir']}`  (slides, caption.txt, post.json)")
