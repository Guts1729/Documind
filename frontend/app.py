"""Streamlit frontend client communicating with the DocuMind FastAPI backend."""
from __future__ import annotations

import json

import streamlit as st

from core.highlighting import highlight_query_terms, highlight_relevant_text
from frontend.api_client import (
    ApiClientError,
    CollectionExpiredOrMissingError,
    DocuMindApiClient,
    DocumentSummary,
    EvaluationMetrics,
    SearchHit,
    UnauthorizedCollectionError,
)
from frontend.appearance import apply_palette, choose_appearance
from frontend.benchmark_view import render_benchmark_viewer
from frontend.config import get_frontend_settings


def build_api_client() -> DocuMindApiClient:
    settings = get_frontend_settings()
    return DocuMindApiClient(
        settings.BACKEND_URL,
        api_prefix=settings.API_PREFIX,
        timeout=settings.REQUEST_TIMEOUT_SECONDS,
    )


def initialize_state() -> None:
    st.session_state.setdefault("collection_id", None)
    st.session_state.setdefault("collection_token", None)
    st.session_state.setdefault("documents", [])
    st.session_state.setdefault("passage_count", 0)
    st.session_state.setdefault("search_notice", "")
    st.session_state.setdefault("search_results", None)
    st.session_state.setdefault("cached_downloads", {})
    st.session_state.setdefault("cached_previews", {})


def _reset_collection_state(notice: str = "") -> None:
    st.session_state["collection_id"] = None
    st.session_state["collection_token"] = None
    st.session_state["documents"] = []
    st.session_state["passage_count"] = 0
    st.session_state["search_results"] = None
    st.session_state["cached_downloads"] = {}
    st.session_state["cached_previews"] = {}
    if notice:
        st.session_state["search_notice"] = notice


def _ensure_collection(client: DocuMindApiClient) -> tuple[str, str]:
    collection_id = st.session_state.get("collection_id")
    collection_token = st.session_state.get("collection_token")
    if collection_id and collection_token:
        return collection_id, collection_token
    creds = client.create_collection()
    st.session_state["collection_id"] = creds.collection_id
    st.session_state["collection_token"] = creds.collection_token
    return creds.collection_id, creds.collection_token


def _sync_collection_summary(client: DocuMindApiClient, collection_id: str, token: str) -> None:
    summary = client.get_collection(collection_id, token)
    st.session_state["documents"] = summary.documents
    st.session_state["passage_count"] = summary.passage_count


def _handle_collection_auth_error() -> None:
    _reset_collection_state()
    st.warning("Your session collection expired or could not be verified. Please re-upload your PDFs to start a new collection.")


def render_results(results: list[SearchHit], query: str) -> None:
    if not results:
        st.info("No matching passages found. Try a different phrase or upload more text.")
        return
    for result in results:
        with st.container(border=True):
            left, right = st.columns([5, 1])
            left.text(f"{result.file_name} · page {result.page_number}")
            right.caption(f"{result.method} · {result.score:.3f}")
            excerpt = result.excerpt
            st.markdown("**Closest matching statement**")
            st.markdown(
                f'<div class="dm-answer">{highlight_relevant_text(excerpt, excerpt, query)}</div>',
                unsafe_allow_html=True,
            )
            if result.fields:
                st.markdown("**Relevant fields found**")
                for field in result.fields:
                    st.markdown(
                        f'<div class="dm-field"><strong>{highlight_query_terms(field.label, query)}:</strong> '
                        f'{highlight_query_terms(field.value, query)}</div>',
                        unsafe_allow_html=True,
                    )
            with st.expander("Show full passage with highlighting"):
                st.markdown(
                    f'<div class="dm-full-passage">{highlight_relevant_text(result.text, excerpt, query)}</div>',
                    unsafe_allow_html=True,
                )


def render_metrics_table(title: str, metrics: EvaluationMetrics) -> None:
    st.markdown(f"**{title}**")
    columns = st.columns(4)
    labels = (
        ("Precision@k", metrics.precision_at_k),
        ("Recall@k", metrics.recall_at_k),
        ("MRR", metrics.mrr),
        ("nDCG@k", metrics.ndcg_at_k),
    )
    for column, (label, value) in zip(columns, labels):
        column.metric(label, "n/a" if value is None else f"{value:.3f}")
    extras: list[str] = []
    if metrics.map_at_k is not None:
        extras.append(f"MAP@k: {metrics.map_at_k:.3f}")
    if metrics.hit_rate_at_k is not None:
        extras.append(f"Hit Rate@k: {metrics.hit_rate_at_k:.3f}")
    if metrics.p50_latency_ms is not None:
        extras.append(f"p50: {metrics.p50_latency_ms:.2f} ms")
    if metrics.p95_latency_ms is not None:
        extras.append(f"p95: {metrics.p95_latency_ms:.2f} ms")
    if extras:
        st.caption(" · ".join(extras))


def _render_benchmark_section(client: DocuMindApiClient) -> None:
    with st.expander("Benchmark suite & performance analysis"):
        try:
            benchmark_payload = client.get_latest_benchmark()
        except ApiClientError as exc:
            st.warning(f"Could not load pre-generated benchmark results: {exc.detail}")
        else:
            if benchmark_payload is None:
                st.info("No pre-generated benchmark results found. Run `python -m benchmarks.run_benchmark` to generate them.")
            else:
                render_benchmark_viewer(benchmark_payload)


def main() -> None:
    st.set_page_config(page_title="DocuMind", page_icon="⌕", layout="wide")
    initialize_state()
    settings = get_frontend_settings()
    client = build_api_client()

    with st.sidebar.expander("Appearance"):
        palette, dark = choose_appearance()
    apply_palette(palette, dark)
    st.title("DocuMind")
    st.caption("Find useful passages across your PDFs, with page references you can return to.")

    model_name = settings.MODEL_NAME
    backend_error: str | None = None
    model_ready = True
    try:
        readiness = client.check_readiness()
        if readiness.model_name:
            model_name = readiness.model_name
        model_ready = readiness.model_loaded
    except ApiClientError as exc:
        backend_error = exc.detail
        model_ready = False

    with st.sidebar:
        st.markdown("### Your collection")
        uploads = st.file_uploader(
            "Add PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            help=(
                f"Up to {settings.MAX_UPLOAD_MB} MB and {settings.MAX_PDF_PAGES} pages per file. "
                "Text-based PDFs only; scanned PDFs need OCR."
            ),
        )
        if st.button("Index PDFs", type="primary", use_container_width=True, disabled=not uploads):
            max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
            valid_payloads: list[tuple[str, bytes]] = []
            problems: list[str] = []
            for uploaded in uploads or []:
                if uploaded.size > max_bytes:
                    problems.append(f"{uploaded.name}: file exceeds the {settings.MAX_UPLOAD_MB} MB limit.")
                    continue
                valid_payloads.append((uploaded.name, uploaded.getvalue()))

            if valid_payloads:
                try:
                    with st.spinner("Embedding passages and building the search index…"):
                        cid, token = _ensure_collection(client)
                        outcome = client.upload_documents(cid, token, valid_payloads)
                        _sync_collection_summary(client, cid, token)
                        st.session_state["search_results"] = None
                    for err in outcome.errors:
                        problems.append(f"{err.file_name}: {err.detail}")
                    if outcome.added_documents:
                        added_passages = sum(doc.passage_count for doc in outcome.added_documents)
                        st.session_state["search_notice"] = (
                            f"Added {added_passages} passages from {len(outcome.added_documents)} PDFs."
                        )
                    elif outcome.skipped_duplicates and not problems:
                        st.session_state["search_notice"] = "These files are already in the current collection."
                except (CollectionExpiredOrMissingError, UnauthorizedCollectionError):
                    _handle_collection_auth_error()
                except ApiClientError as exc:
                    if exc.code == "MODEL_NOT_READY":
                        st.warning(f"{exc.detail} Please wait a moment and try again.")
                    else:
                        problems.append(exc.detail)
            for problem in problems:
                st.error(problem)

        if st.session_state["search_notice"]:
            st.success(st.session_state["search_notice"])
            st.session_state["search_notice"] = ""

        documents: list[DocumentSummary] = st.session_state["documents"]
        if documents:
            indexed_files = sorted({doc.file_name for doc in documents})
            st.caption(f"{len(indexed_files)} PDFs · {st.session_state['passage_count']} passages")
            for name in indexed_files:
                st.text(name)
            if st.button("Clear this session's collection", use_container_width=True):
                cid = st.session_state.get("collection_id")
                token = st.session_state.get("collection_token")
                if cid and token:
                    try:
                        client.delete_collection(cid, token)
                    except (CollectionExpiredOrMissingError, UnauthorizedCollectionError):
                        pass
                    except ApiClientError as exc:
                        st.error(exc.detail)
                _reset_collection_state()
                st.rerun()

        st.divider()
        st.caption(f"Model: `{model_name}`")
        if backend_error:
            st.warning(backend_error)
        elif not model_ready:
            st.caption("Backend embedding model is still loading…")
        else:
            st.caption("The model weights download the first time the backend initializes.")

    if not documents:
        st.info("Upload text-based PDFs in the sidebar, then choose Index PDFs.")
        _render_benchmark_section(client)
        return

    with st.form("search"):
        query_column, k_column = st.columns([5, 1])
        query = query_column.text_input(
            "Ask a question about your PDFs",
            placeholder="e.g. What is DMB, and how does it improve haze removal?",
        )
        k = k_column.selectbox("Results", [3, 5, 10], index=1)
        search = st.form_submit_button("Search", type="primary")
    if search:
        query = query.strip()
        if query:
            cid = st.session_state.get("collection_id")
            token = st.session_state.get("collection_token")
            if cid and token:
                try:
                    with st.spinner("Finding evidence…"):
                        response = client.search(
                            cid,
                            token,
                            query,
                            k=k,
                            methods=("hybrid", "semantic", "bm25", "tfidf"),
                            include_fields=True,
                        )
                    st.session_state["search_results"] = (query, response.results)
                except (CollectionExpiredOrMissingError, UnauthorizedCollectionError):
                    _handle_collection_auth_error()
                except ApiClientError as exc:
                    if exc.code == "MODEL_NOT_READY":
                        st.warning(f"{exc.detail} Please wait a moment and try searching again.")
                    else:
                        st.error(exc.detail)
            else:
                _handle_collection_auth_error()
        else:
            st.session_state["search_results"] = None

    if st.session_state["search_results"]:
        query, results_by_method = st.session_state["search_results"]
        hybrid_hits = results_by_method.get("hybrid", [])
        semantic_hits = results_by_method.get("semantic", [])
        bm25_hits = results_by_method.get("bm25", [])
        tfidf_hits = results_by_method.get("tfidf", [])

        hybrid_tab, semantic_tab, bm25_tab, baseline_tab = st.tabs([
            "Hybrid (recommended)",
            "Question-based semantic",
            "BM25 lexical",
            "TF-IDF baseline",
        ])
        with hybrid_tab:
            st.caption("Combines FAISS semantic and BM25 lexical rankings using Reciprocal Rank Fusion (RRF).")
            render_results(hybrid_hits, query)
        with semantic_tab:
            st.caption("Matches your question and exact terms, then ranks the closest statements. Check each statement against its source.")
            render_results(semantic_hits, query)
        with bm25_tab:
            st.caption("BM25 lexical ranking with length normalization and exact keyword matching.")
            render_results(bm25_hits, query)
        with baseline_tab:
            st.caption("Lexical comparison using word and two-word TF-IDF features.")
            render_results(tfidf_hits, query)

        preview_candidates = hybrid_hits or semantic_hits or bm25_hits or tfidf_hits
        if preview_candidates:
            with st.expander("Inspect the original PDF page"):
                result = st.selectbox(
                    "Source page",
                    preview_candidates,
                    format_func=lambda hit: f"{hit.rank}. {hit.file_name} · page {hit.page_number}",
                )
                if st.checkbox("Show PDF page"):
                    cid = st.session_state.get("collection_id")
                    token = st.session_state.get("collection_token")
                    if cid and token:
                        download_cache: dict[str, tuple[str, bytes]] = st.session_state["cached_downloads"]
                        if result.document_id not in download_cache:
                            try:
                                download_cache[result.document_id] = client.download_document(
                                    cid, token, result.document_id
                                )
                            except (CollectionExpiredOrMissingError, UnauthorizedCollectionError):
                                _handle_collection_auth_error()
                                download_cache = {}
                            except ApiClientError as exc:
                                st.warning(f"Could not fetch source PDF: {exc.detail}")
                        if result.document_id in download_cache:
                            dl_name, pdf_bytes = download_cache[result.document_id]
                            st.download_button(
                                "Download source PDF",
                                pdf_bytes,
                                file_name=dl_name,
                                mime="application/pdf",
                                on_click="ignore",
                            )

                        preview_key = (result.document_id, result.page_number, result.excerpt, dark)
                        preview_cache: dict[tuple[str, int, str, bool], object] = st.session_state["cached_previews"]
                        if preview_key not in preview_cache:
                            try:
                                preview_cache[preview_key] = client.get_page_preview(
                                    cid,
                                    token,
                                    result.document_id,
                                    result.page_number,
                                    excerpt=result.excerpt,
                                    dark=dark,
                                )
                            except (CollectionExpiredOrMissingError, UnauthorizedCollectionError):
                                _handle_collection_auth_error()
                            except ApiClientError as exc:
                                st.warning(f"Could not render the source page: {exc.detail}")
                        if preview_key in preview_cache:
                            preview = preview_cache[preview_key]
                            st.image(preview.image_bytes, caption=f"{result.file_name} · page {result.page_number}")
                            if not preview.excerpt_matched:
                                st.caption(
                                    "The extracted statement could not be located exactly on the PDF page. "
                                    "Use the highlighted passage above."
                                )
    else:
        st.info("Enter a question or phrase to search the indexed passages.")

    st.divider()
    with st.expander("Evaluate against labeled queries"):
        st.write("Paste a JSON array of queries and relevant source pages. Use labels that match filenames in the current collection.")
        default_json = '[\n  {"query": "example question", "relevant": [{"file": "example.pdf", "page": 1}] }\n]'
        label_text = st.text_area("Labeled queries", value=default_json, height=130)
        if st.button("Evaluate retrieval", disabled=not documents):
            try:
                examples = json.loads(label_text)
                if not isinstance(examples, list) or not examples:
                    raise ValueError("Provide a non-empty JSON array")
                for example in examples:
                    if (
                        not isinstance(example, dict)
                        or not isinstance(example.get("query"), str)
                        or not isinstance(example.get("relevant"), list)
                    ):
                        raise ValueError("Each item needs a query string and a relevant array")
                    labels = example["relevant"]
                    if not labels or any(
                        not isinstance(label, dict) or not isinstance(label.get("file"), str)
                        for label in labels
                    ):
                        raise ValueError("Each relevant label needs a file name and may include a page number")
                    if any(
                        "page" in label
                        and (not isinstance(label["page"], int) or isinstance(label["page"], bool) or label["page"] < 1)
                        for label in labels
                    ):
                        raise ValueError("Relevant page numbers must be positive integers")

                cid = st.session_state.get("collection_id")
                token = st.session_state.get("collection_token")
                if not (cid and token):
                    _handle_collection_auth_error()
                else:
                    eval_resp = client.evaluate(
                        cid,
                        token,
                        examples,
                        k=k,
                        methods=("hybrid", "semantic", "bm25", "tfidf"),
                    )
                    st.caption(f"Macro-average across {eval_resp.query_count} labeled queries at k={eval_resp.k}.")
                    row1_left, row1_right = st.columns(2)
                    with row1_left:
                        render_metrics_table("Hybrid retrieval (RRF)", eval_resp.metrics["hybrid"])
                    with row1_right:
                        render_metrics_table("Semantic retrieval", eval_resp.metrics["semantic"])
                    row2_left, row2_right = st.columns(2)
                    with row2_left:
                        render_metrics_table("BM25 lexical", eval_resp.metrics["bm25"])
                    with row2_right:
                        render_metrics_table("TF-IDF baseline", eval_resp.metrics["tfidf"])
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                st.error(f"Could not evaluate these labels: {exc}")
            except (CollectionExpiredOrMissingError, UnauthorizedCollectionError):
                _handle_collection_auth_error()
            except ApiClientError as exc:
                st.error(f"Could not evaluate these labels: {exc.detail}")

    _render_benchmark_section(client)
