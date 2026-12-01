"""
Streamlit UI for the Research Copilot (calls FastAPI when configured).

Set `COPILOT_API_BASE` to the backend URL (default http://127.0.0.1:8000).
"""

from __future__ import annotations

import copy
import json
import os
import re
import statistics
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import httpx
import networkx as nx
import pandas as pd
import streamlit as st

API_BASE = os.environ.get("COPILOT_API_BASE", "http://127.0.0.1:8000")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_CIT_BRACK = re.compile(r"\[(\d+)\]")

try:
    from evaluation.metrics import run_eval_bundle  # noqa: E402
    from retrieval.models import DocumentChunk, RetrievedPassage  # noqa: E402
except ImportError:
    run_eval_bundle = None  # type: ignore[assignment]
    DocumentChunk = None  # type: ignore[misc, assignment]
    RetrievedPassage = None  # type: ignore[misc, assignment]

# Keep UI responsive: huge JSON / dense graphs can freeze or crash the browser.
_MAX_AUDIT_ROWS = 25
_MAX_CHUNK_TEXT_COL = 600
_MAX_GRAPH_NODES = 48
_MAX_TRACE_JSON_CHARS = 12_000


def _truncate_audit_for_ui(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    """Drop massive row lists from retrieval_audit (full previews can hang Streamlit)."""
    m = copy.deepcopy(dict(metrics))
    retrieval = m.get("retrieval")
    if not isinstance(retrieval, dict):
        return m
    audit = retrieval.get("retrieval_audit")
    if not isinstance(audit, dict):
        return m
    for pool_key in ("pre_rerank_balanced_pool", "post_rerank_per_document"):
        pool = audit.get(pool_key)
        if isinstance(pool, dict) and "rows" in pool:
            rows = pool["rows"]
            if isinstance(rows, list) and len(rows) > _MAX_AUDIT_ROWS:
                pool["rows"] = rows[:_MAX_AUDIT_ROWS]
                pool["_rows_total"] = len(rows)
                pool["_rows_truncated_note"] = (
                    f"Showing first {_MAX_AUDIT_ROWS} of {len(rows)} rows (UI cap)."
                )
    return m


def passages_table_rows(passages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Narrow columns + truncated text so json_normalize does not explode memory."""
    out: List[Dict[str, Any]] = []
    for p in passages:
        text = str(p.get("text", ""))
        if len(text) > _MAX_CHUNK_TEXT_COL:
            text = text[: _MAX_CHUNK_TEXT_COL] + "…"
        meta = p.get("metadata") or {}
        scores = p.get("scores") or {}
        out.append(
            {
                "chunk_id": p.get("chunk_id"),
                "document_id": meta.get("document_id"),
                "title": meta.get("title") or meta.get("canonical_label"),
                "text_preview": text,
                "dense": scores.get("dense"),
                "bm25": scores.get("bm25"),
                "rrf": scores.get("rrf"),
                "rerank": scores.get("rerank"),
            }
        )
    return out


def api_post(path: str, **kwargs: Any) -> Dict[str, Any]:
    url = f"{API_BASE.rstrip('/')}{path}"
    # Generous: rate-limit retries on free models can take several minutes.
    with httpx.Client(timeout=900.0) as client:
        r = client.post(url, **kwargs)
        if r.status_code >= 400:
            err_text = r.text
            try:
                j = r.json()
                err_text = str(j.get("message") or j.get("detail") or j)
            except Exception:
                pass
            raise RuntimeError(f"API {r.status_code} on {path}: {err_text}") from None
        return r.json()


def render_trace(trace: List[Dict[str, Any]]) -> None:
    st.subheader("Agent trace")
    for row in trace:
        raw = json.dumps(row, default=str, ensure_ascii=False)
        if len(raw) > _MAX_TRACE_JSON_CHARS:
            st.code(raw[:_MAX_TRACE_JSON_CHARS] + "\n… [truncated]", language="json")
        else:
            st.json(row)


def render_graph(passages: List[Dict[str, Any]]) -> None:
    """Visualize chunk adjacency for chunks from the same source document."""
    if not passages:
        return
    st.subheader("Retrieval graph (same-document cliques)")
    g = nx.Graph()
    for p in passages:
        cid = p.get("chunk_id", "?")
        meta = p.get("metadata") or {}
        lab = str(meta.get("title") or meta.get("document_id", cid))[:40]
        g.add_node(cid, label=lab)
    doc_groups: Dict[str, List[str]] = {}
    for p in passages:
        doc_id = str((p.get("metadata") or {}).get("document_id", "single"))
        doc_groups.setdefault(doc_id, []).append(p.get("chunk_id", "?"))
    for ids in doc_groups.values():
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                g.add_edge(ids[i], ids[j])
    if g.number_of_nodes() == 0:
        return
    n_max = _MAX_GRAPH_NODES
    if g.number_of_nodes() > n_max or g.number_of_edges() > n_max * 4:
        st.caption(
            f"Graph skipped (too dense for browser: {g.number_of_nodes()} nodes, "
            f"{g.number_of_edges()} edges; cap ~{n_max} nodes). Summary only."
        )
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm

        doc_ids = sorted({str((p.get("metadata") or {}).get("document_id", "?")) for p in passages})
        cmap = cm.get_cmap("tab20", max(len(doc_ids), 1))
        doc_color = {did: cmap(i % cmap.N) for i, did in enumerate(doc_ids)}
        colors = [
            doc_color.get(str((p.get("metadata") or {}).get("document_id", "?")), "#4e79a7")
            for p in passages
        ]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        pos = nx.spring_layout(g, seed=42, k=0.8 / max(1, g.number_of_nodes() ** 0.5))
        nx.draw_networkx_nodes(g, pos, ax=ax, node_color=colors, node_size=360)
        nx.draw_networkx_edges(g, pos, ax=ax, alpha=0.35)
        labels = {n: str(g.nodes[n].get("label", n))[:18] for n in g.nodes}
        nx.draw_networkx_labels(g, pos, labels=labels, ax=ax, font_size=7)
        ax.axis("off")
        fig.patch.set_facecolor("#fafafa")
        st.caption(
            f"Nodes: {g.number_of_nodes()} · same-document edges: {g.number_of_edges()} · "
            "colors map to distinct source `document_id` values."
        )
        st.pyplot(fig)
        plt.close(fig)
    except Exception:
        st.info("Graph rendering unavailable (matplotlib issue).")


def render_source_coverage(passages: List[Dict[str, Any]], metrics: Mapping[str, Any]) -> None:
    st.subheader("Source coverage")
    ret = metrics.get("retrieval") if isinstance(metrics, dict) else {}
    if not isinstance(ret, dict):
        ret = {}
    pdc = ret.get("per_document_coverage") or {}
    if not pdc and passages:
        tally: Dict[str, int] = {}
        for p in passages:
            did = str((p.get("metadata") or {}).get("document_id", "?"))
            tally[did] = tally.get(did, 0) + 1
        pdc = dict(sorted(tally.items(), key=lambda x: -x[1]))
    corpus_n = ret.get("corpus_document_count")
    scope = ret.get("document_scope") or {}
    if isinstance(scope, dict) and scope.get("per_document_scores"):
        st.caption("Top scoped sources (dense probe): " + ", ".join(
            f"`{k[:10]}…` {v}" for k, v in list(scope["per_document_scores"].items())[:8]
        ))
    if pdc:
        df_cov = pd.DataFrame(
            [{"source (doc id prefix)": k[:14] + "…", "chunks in prompt": v} for k, v in pdc.items()]
        )
        st.bar_chart(df_cov.set_index("source (doc id prefix)")["chunks in prompt"])
        if corpus_n:
            ratio = len(pdc) / max(int(corpus_n), 1)
            st.metric(
                "Sources represented in context",
                f"{len(pdc)} / {corpus_n}",
                help="Distinct document_ids with ≥1 chunk after rerank / merge.",
            )
            st.caption(f"Share of indexed corpus surfaced: **{ratio:.0%}** (retrieval diversity).")
    else:
        st.caption("Run the pipeline to populate per-source chunk counts.")


def render_chunk_provenance(passages: List[Dict[str, Any]]) -> None:
    st.subheader("Chunk provenance")
    if not passages:
        return
    for i, p in enumerate(passages, start=1):
        meta = p.get("metadata") or {}
        label = (
            meta.get("title")
            or meta.get("canonical_label")
            or meta.get("original_filename")
            or meta.get("document_id")
            or p.get("chunk_id")
        )
        with st.expander(f"[{i}] {str(label)[:72]}", expanded=False):
            st.json(
                {
                    "chunk_id": p.get("chunk_id"),
                    "document_id": meta.get("document_id"),
                    "chunk_index": meta.get("chunk_index"),
                    "source_uri": (p.get("source_uri") or meta.get("source_uri")),
                    "metadata": meta,
                    "scores": p.get("scores") or {},
                },
                expanded=False,
            )


def render_evidence_trace(answer: str, passages: List[Dict[str, Any]]) -> None:
    st.subheader("Evidence trace")
    if not passages:
        st.caption("No retrieved passages to align with bracket citations like [1], [2].")
        return
    hits = []
    for m in _CIT_BRACK.finditer(answer or ""):
        n = int(m.group(1))
        if 1 <= n <= len(passages):
            pr = passages[n - 1]
            meta = pr.get("metadata") or {}
            hits.append(
                {
                    "citation": f"[{n}]",
                    "chunk_id": pr.get("chunk_id"),
                    "title": meta.get("title") or meta.get("canonical_label"),
                }
            )
    if hits:
        st.dataframe(pd.DataFrame(hits), use_container_width=True, hide_index=True)
    else:
        st.caption(
            "No `[n]` citations detected in the answer — enable numbered citations in prompts "
            "or map claims manually to the chunk table above."
        )


def _passages_to_eval_payload(passages: List[Dict[str, Any]]) -> List[RetrievedPassage]:
    if RetrievedPassage is None or DocumentChunk is None:
        return []
    out: List[RetrievedPassage] = []
    for p in passages:
        meta = p.get("metadata") or {}
        ch = DocumentChunk(
            id=str(p.get("chunk_id") or ""),
            text=str(p.get("text") or ""),
            source_uri=str(p.get("source_uri") or ""),
            document_id=str(meta.get("document_id") or "unknown"),
            metadata=dict(meta),
        )
        out.append(RetrievedPassage(chunk=ch))
    return out


def render_last_run_eval(res: Mapping[str, Any], judge: bool = False) -> None:
    if not run_eval_bundle:
        st.warning("Evaluation helpers unavailable (import path).")
        return
    q = str(st.session_state.get("last_query") or res.get("query") or "")
    ans = str(res.get("answer") or "")
    passages = res.get("retrieved") or []
    ctx = "\n\n".join(str(p.get("text") or "") for p in passages)
    sc = run_eval_bundle(q, ans, ctx, _passages_to_eval_payload(passages))
    cols = st.columns(4)
    d = sc.to_dict()
    cols[0].metric("Faithfulness / groundedness (lexical)", f"{d['faithfulness']:.3f}")
    cols[1].metric("Answer relevance", f"{d['answer_relevance']:.3f}")
    cols[2].metric("Retrieval recall (query→passages)", f"{d['retrieval_recall']:.3f}")
    cols[3].metric("Hallucination risk", f"{d['hallucination_risk']:.3f}")
    if judge:
        try:
            body = {
                "query": q,
                "answer": ans,
                "context": ctx,
                "retrieved": passages,
                "use_llm_judge": True,
            }
            ev = api_post("/evaluate", json=body)
            lj = ev.get("llm_judge") or {}
            if lj:
                st.json({"llm_judge": lj, "usage": ev.get("llm_judge_usage")})
        except Exception as ex:
            st.caption(f"LLM judge skipped: {ex}")


def load_gold_benchmark_rows() -> tuple[List[Dict[str, Any]], Optional[str]]:
    gold = PROJECT_ROOT / "benchmarks" / "gold_eval.jsonl"
    if not gold.exists():
        return [], f"(missing {gold})"
    rows_out: List[Dict[str, Any]] = []
    for line in gold.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows_out.append(json.loads(line))
    return rows_out, None


def render_static_benchmark_table() -> None:
    if not run_eval_bundle:
        st.info("Evaluation helpers unavailable (could not import project modules).")
        return
    rows_raw, err = load_gold_benchmark_rows()
    if err:
        st.caption(f"Gold benchmark file not found {err}")
        return
    if not rows_raw:
        st.caption("Gold file exists but has no rows.")
        return
    faith: List[float] = []
    rel: List[float] = []
    rec: List[float] = []
    hall: List[float] = []
    display: List[Dict[str, Any]] = []
    for row in rows_raw:
        q = row["query"]
        a = row["answer"]
        c = row["context"]
        d = run_eval_bundle(q, a, c, []).to_dict()
        faith.append(d["faithfulness"])
        rel.append(d["answer_relevance"])
        rec.append(d["retrieval_recall"])
        hall.append(d["hallucination_risk"])
        display.append({"query (trimmed)": q[:56] + ("…" if len(q) > 56 else ""), **d})
    st.dataframe(pd.DataFrame(display), use_container_width=True, height=min(420, 120 + 28 * len(display)))
    st.caption(
        f"Lexical means — faithfulness **{statistics.mean(faith):.3f}**, relevance **{statistics.mean(rel):.3f}**, "
        f"retrieval recall **{statistics.mean(rec):.3f}**, hallucination risk **{statistics.mean(hall):.3f}** "
        f"(`benchmarks/gold_eval.jsonl`, n={len(display)})."
    )


def render_before_after_panel() -> None:
    snap_path = PROJECT_ROOT / "benchmarks" / "dashboard_snapshot.json"
    if not snap_path.exists():
        st.caption("Optional: add `benchmarks/dashboard_snapshot.json` for a before/after story.")
        return
    try:
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
    except Exception as ex:
        st.caption(f"Could not read snapshot: {ex}")
        return
    b = snap.get("before") or {}
    a = snap.get("after") or {}
    label = snap.get("label") or "Benchmark narrative"
    st.markdown(f"**{label}**")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Before")
        st.json(b)
    with c2:
        st.markdown("##### After")
        st.json(a)


def index_files(ups: List[Any], title: str, ocr: bool) -> Dict[str, List[str]]:
    """Send each file to the API and collect what succeeded and what did not."""
    ok: List[str] = []
    problems: List[str] = []
    n_docs = len(ups)
    with httpx.Client(timeout=900.0) as client:
        for i, up in enumerate(ups):
            stem = Path(up.name).stem
            doc_title = f"{title.strip()} — {stem}" if title and title.strip() else stem
            # Rebuild BM25 only on the final file — avoids ~N full-corpus spikes for N uploads.
            defer_bm25 = bool(n_docs > 1 and i < n_docs - 1)
            try:
                r = client.post(
                    f"{API_BASE.rstrip('/')}/upload",
                    files={"file": (up.name, up.getvalue(), up.type or "application/octet-stream")},
                    data={"title": doc_title, "use_ocr": ocr},
                    params={"defer_hybrid_refresh": "true" if defer_bm25 else "false"},
                )
            except httpx.HTTPError as exc:
                problems.append(
                    f"{up.name}: could not reach the API ({type(exc).__name__}). "
                    "Check that the 'Copilot API' window is running, then choose the file again."
                )
                continue
            try:
                j = r.json()
            except ValueError:
                j = {}
            if r.status_code != 200:
                problems.append(f"{up.name}: {j.get('message') or j.get('detail') or r.text}")
            elif j.get("excluded_from_search"):
                problems.append(
                    f"{up.name}: indexed but NOT searchable because the name matches the "
                    "resume/CV filter. Rename the file and choose it again."
                )
            else:
                note = " (already indexed)" if j.get("deduplicated") else ""
                ok.append(f"{up.name}: ready, {j.get('chunks', '?')} text sections{note}")
        if problems:
            # A failed last file would otherwise leave keyword search out of date.
            try:
                client.post(f"{API_BASE.rstrip('/')}/refresh-retriever")
            except httpx.HTTPError:
                pass
    return {"ok": ok, "problems": problems}


def render_upload_report() -> None:
    report = st.session_state.get("upload_report")
    if not report:
        return
    if report["ok"]:
        st.success("\n\n".join(report["ok"]))
    if report["problems"]:
        st.error("\n\n".join(report["problems"]))


def render_indexed_documents() -> None:
    try:
        with httpx.Client(timeout=10.0) as client:
            docs = client.get(f"{API_BASE.rstrip('/')}/documents").raise_for_status().json()["documents"]
    except Exception:
        st.warning("Cannot reach the API. Wait a few seconds, then refresh this page.")
        return
    st.markdown(f"**Indexed documents: {len(docs)}**")
    if not docs:
        st.caption("Nothing indexed yet. Choose your files above.")
    for d in docs:
        note = "" if d["searchable"] else " — not searchable"
        st.caption(f"• {d['name']} ({d['chunks']} sections){note}")


def render_query_passages(res: Mapping[str, Any]) -> None:
    st.subheader("Direct retrieval: matching passages (no AI answer)")
    passages = res.get("passages") or []
    if not passages:
        st.info("No matching passages. Check that your files appear under 'Indexed documents'.")
    for i, p in enumerate(passages, start=1):
        meta = p.get("metadata") or {}
        name = meta.get("original_filename") or meta.get("title") or meta.get("document_id")
        st.markdown(f"**{i}. {name}**")
        st.text(textwrap.fill(" ".join(str(p.get("text", "")).split()), width=100))


def main() -> None:
    st.set_page_config(page_title="Research Copilot", layout="wide")
    st.title("Enterprise Research Copilot")
    st.caption(f"API: `{API_BASE}`")

    if "session_id" not in st.session_state:
        st.session_state.session_id = None

    if "upload_widget_epoch" not in st.session_state:
        st.session_state.upload_widget_epoch = 0

    with st.sidebar:
        st.header("Ingestion")
        st.caption(
            "Choose your files and wait for them to appear under 'Indexed documents'."
        )
        title = st.text_input(
            "Optional title prefix (set before choosing files)",
        )
        ocr = st.checkbox("OCR fallback for scanned PDFs (set before choosing files)", value=False)
        ups = st.file_uploader(
            "Upload document(s) — indexing starts automatically",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            key=f"doc_batch_{st.session_state.upload_widget_epoch}",
        )
        if ups:
            # Index as soon as files are chosen: with a separate button it was easy to
            # ask a question before anything had been indexed.
            with st.spinner("Reading and indexing your files…"):
                st.session_state.upload_report = index_files(ups, title, ocr)
            st.session_state.upload_widget_epoch += 1
            st.rerun()
        render_upload_report()
        render_indexed_documents()

        st.divider()
        web = st.checkbox("Enable web search tool in retrieval", value=False)
        scope_docs = st.checkbox(
            "Limit retrieval to query-relevant sources (recommended with 5+ documents)",
            value=True,
            help="Scores each uploaded source against your question; hybrid search runs only "
            "within the top-ranked documents. Turns off irrelevant corpora contamination.",
        )
        show_graph = st.checkbox(
            "Show matplotlib retrieval graph after each run",
            value=False,
            help="Drawing the graph allocates memory and can stall weak GPUs; leave off unless you need it.",
        )

        st.caption(
            "Backend may exclude uploads whose **title/filename** match patterns in "
            "`RETRIEVAL_EXCLUDE_LABEL_SUBSTRINGS` (default blocks *resume*/*cv* noise)."
        )

    tab_research, tab_eval = st.tabs(["Research pipeline", "Evaluation dashboard"])

    with tab_research:
        q = st.text_area("Research question", height=120, key="research_q")
        col_a, col_b = st.columns(2)
        with col_a:
            run_pipeline = st.button("Run multi-agent pipeline")
            if run_pipeline and not q.strip():
                st.warning("Type a question in the box above, then click the button again.")
            elif run_pipeline:
                try:
                    body = {
                        "message": q,
                        "session_id": st.session_state.session_id,
                        "enable_web": web,
                        "scope_to_relevant_documents": scope_docs,
                    }
                    res = api_post("/chat", json=body)
                    st.session_state.session_id = res.get("session_id")
                    st.session_state.last = res
                    st.session_state.last_query = q
                    st.session_state.view = "answer"
                except Exception as e:
                    st.error(str(e))
        with col_b:
            run_query = st.button("Direct retrieval (/query)")
            if run_query and not q.strip():
                st.warning("Type a question in the box above, then click the button again.")
            elif run_query:
                try:
                    res = api_post(
                        "/query",
                        json={
                            "query": q,
                            "enable_web": web,
                            "scope_to_relevant_documents": scope_docs,
                        },
                    )
                    st.session_state.query_only = res
                    st.session_state.view = "query"
                except Exception as e:
                    st.error(str(e))

        # Show only what the last button produced, so an older answer is not mistaken for it.
        view = st.session_state.get("view")
        if view == "query" and st.session_state.get("query_only"):
            render_query_passages(st.session_state.query_only)

        if view == "answer" and st.session_state.get("last"):
            res = st.session_state.last
            st.subheader("Answer")
            st.markdown(res.get("answer", ""))

            with st.expander("Quick lexical evaluation (last run)", expanded=False):
                render_last_run_eval(res, judge=False)

            with st.expander("Executive analysis (intermediate)"):
                st.markdown(res.get("analysis", ""))

            st.subheader("Planner output")
            st.json(res.get("plan", []))

            passages = res.get("retrieved", [])
            m = res.get("metrics") or {}
            m_safe = _truncate_audit_for_ui(m)
            render_source_coverage(passages, m_safe)

            st.subheader("Retrieved chunks")
            if passages:
                slim = passages_table_rows(passages)
                st.dataframe(
                    pd.DataFrame(slim),
                    use_container_width=True,
                    height=min(400, 120 + 28 * len(slim)),
                )
            render_chunk_provenance(passages)
            render_evidence_trace(str(res.get("answer", "")), passages)

            if passages and show_graph:
                render_graph(passages)
            elif passages:
                st.caption(
                    "Retrieval graph hidden (enable in sidebar → Show matplotlib retrieval graph)."
                )
            render_trace(res.get("trace", []))

            st.subheader("Metrics")
            dm = (m_safe.get("retrieval") or {}).get("retrieval_audit", {}).get(
                "document_metrics"
            )
            if dm:
                st.subheader("Document bottleneck summary (pre vs post rerank)")
                st.dataframe(pd.DataFrame(dm), use_container_width=True)
            with st.expander("Full metrics (audit rows capped for UI)", expanded=False):
                st.json(m_safe)

    with tab_eval:
        st.markdown(
            "Production-style signals: **faithfulness** (lexical groundedness), **retrieval recall**, "
            "**hallucination risk** (novel tokens), plus optional LLM judge."
        )
        render_static_benchmark_table()
        st.divider()
        render_before_after_panel()
        st.divider()
        if st.session_state.get("last"):
            want_judge = st.checkbox(
                "Run LLM-as-judge on last pipeline answer (adds one model call)",
                value=False,
            )
            render_last_run_eval(st.session_state.last, judge=want_judge)
        else:
            st.caption("Run the multi-agent pipeline in the first tab to score the last answer here.")


if __name__ == "__main__":
    main()
