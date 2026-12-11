"""RAG pipelines: Q&A with citations, summarization, comparison, reports, gap agent."""
from collections import defaultdict

from app.llm import LLM
from app.retrieval import HybridRetriever
from app.vectorstore import VectorStore

ANSWER_SYSTEM = (
    "You are a careful research assistant. Answer ONLY using the numbered context "
    "passages. Cite every claim with its passage number like [1] or [2][3]. "
    "If the context does not contain the answer, say so clearly instead of guessing."
)


def format_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] (source: {c['metadata']['filename']}, page {c['metadata']['page']})\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )


def to_sources(chunks: list[dict]) -> list[dict]:
    return [
        {"id": i, "filename": c["metadata"]["filename"], "page": c["metadata"]["page"],
         "doc_id": c["metadata"]["doc_id"], "snippet": c["text"][:500],
         "score": round(c.get("score", 0.0), 4)}
        for i, c in enumerate(chunks, start=1)
    ]


class RAGService:
    def __init__(self, store: VectorStore, llm: LLM):
        self.store, self.llm = store, llm
        self.retriever = HybridRetriever(store, llm)

    # 1. Question answering ---------------------------------------------------------
    def ask(self, question, doc_ids=None, k=6, expand=True, rerank=True) -> dict:
        chunks = self.retriever.retrieve(question, k, doc_ids, expand, rerank)
        if not chunks:
            return {"answer": "No documents available to answer this question.",
                    "sources": []}
        answer = self.llm.generate(
            f"Context:\n{format_context(chunks)}\n\nQuestion: {question}\n\nAnswer:",
            system=ANSWER_SYSTEM,
        )
        return {"answer": answer, "sources": to_sources(chunks)}

    # 2. Map-reduce summarization -----------------------------------------------------
    def summarize(self, doc_id: str, max_batch_chars: int = 12000) -> dict:
        chunks = self.store.get_all([doc_id])
        if not chunks:
            raise ValueError("Document not found")
        batches, current, size = [], [], 0
        for c in chunks:
            if size + len(c["text"]) > max_batch_chars and current:
                batches.append(current)
                current, size = [], 0
            current.append(c)
            size += len(c["text"])
        batches.append(current)

        partials = []
        for b in batches:
            text = "\n".join(f"(p.{c['metadata']['page']}) {c['text']}" for c in b)
            partials.append(self.llm.generate(
                f"Summarize the key points of this excerpt in 150-250 words:\n\n{text}"
            ))
        # Reduce hierarchically until it fits in one prompt.
        while len(partials) > 1 and sum(map(len, partials)) > max_batch_chars:
            half = (len(partials) + 1) // 2
            partials = [
                self.llm.generate("Merge these partial summaries into one:\n\n"
                                  + "\n\n".join(partials[i:i + 2]))
                for i in range(0, len(partials), 2)
            ][:max(half, 1)]
        final = self.llm.generate(
            "Write a structured summary of this document in markdown with sections: "
            "**Objective**, **Method**, **Key Findings**, **Limitations**, **Conclusion**. "
            "Omit a section if the document has no relevant content.\n\n"
            + "\n\n".join(partials)
        )
        return {"summary": final, "chunks_processed": len(chunks)}

    # 3. Cross-document comparison ---------------------------------------------------
    def compare(self, question: str, doc_ids: list[str], k_per_doc: int = 4) -> dict:
        all_chunks, sections = [], []
        for doc_id in doc_ids:
            chunks = self.retriever.retrieve(question, k_per_doc, [doc_id])
            all_chunks.extend(chunks)
            if chunks:
                name = chunks[0]["metadata"]["filename"]
                start = len(all_chunks) - len(chunks) + 1
                body = "\n".join(
                    f"[{start + j}] (p.{c['metadata']['page']}) {c['text']}"
                    for j, c in enumerate(chunks)
                )
                sections.append(f"=== Document: {name} ===\n{body}")
        if not sections:
            return {"comparison": "No relevant content found.", "sources": []}
        comparison = self.llm.generate(
            f"Compare the documents below with respect to: {question}\n\n"
            + "\n\n".join(sections) +
            "\n\nProduce markdown with: (1) a comparison table (rows = aspects, "
            "columns = documents), (2) points of agreement, (3) contradictions or "
            "differences, (4) a short conclusion. Cite passages like [3]. "
            "Use only the provided text.",
            system=ANSWER_SYSTEM,
        )
        return {"comparison": comparison, "sources": to_sources(all_chunks)}

    # 4. Research report ----------------------------------------------------------------
    def report(self, topic: str, doc_ids=None, n_sections: int = 5) -> dict:
        plan = self.llm.generate_json(
            f"Plan a research report on: '{topic}'. Return {n_sections} sections as JSON: "
            '{"sections": [{"title": "...", "question": "a specific question this '
            'section should answer from the documents"}]}'
        )
        parts = [f"# Research Report: {topic}\n"]
        for sec in plan.get("sections", [])[:n_sections]:
            res = self.ask(sec["question"], doc_ids)
            refs = "; ".join(f"[{s['id']}] {s['filename']} p.{s['page']}" for s in res["sources"])
            parts.append(f"## {sec['title']}\n\n{res['answer']}\n\n*Sources: {refs}*\n")
        return {"report": "\n".join(parts)}

    # 5. Agent: identify gaps and suggest further research --------------------------------
    def research_gaps(self, question: str, doc_ids=None) -> dict:
        """Draft -> critique -> targeted re-retrieval -> revise -> report what's still missing."""
        steps = []
        first = self.ask(question, doc_ids)
        steps.append("Drafted an initial answer from retrieved evidence.")

        critique = self.llm.generate_json(
            f"Question: {question}\n\nDraft answer:\n{first['answer']}\n\n"
            "Critically assess the draft. Return JSON: "
            '{"missing_information": ["facts needed but absent"], '
            '"follow_up_queries": ["up to 3 short search queries to look for them in the documents"], '
            '"is_complete": true/false}'
        )
        steps.append(f"Self-critique found {len(critique.get('missing_information', []))} gap(s).")

        sources = {(s["doc_id"], s["page"]): s for s in first["sources"]}
        answer = first["answer"]
        new_chunks = []
        if not critique.get("is_complete", True):
            seen = {(s["doc_id"], s["page"]) for s in first["sources"]}
            for q in critique.get("follow_up_queries", [])[:3]:
                for c in self.retriever.retrieve(q, 3, doc_ids, expand=False):
                    key = (c["metadata"]["doc_id"], c["metadata"]["page"])
                    if key not in seen:
                        seen.add(key)
                        new_chunks.append(c)
            steps.append(f"Ran follow-up retrieval; found {len(new_chunks)} new passage(s).")
            if new_chunks:
                answer = self.llm.generate(
                    f"Question: {question}\n\nDraft answer:\n{first['answer']}\n\n"
                    f"Additional context:\n{format_context(new_chunks)}\n\n"
                    "Revise the answer using the additional context where relevant. "
                    "Cite additional passages as [1], [2], ... from the additional context "
                    "list and say clearly what remains unanswered.",
                    system=ANSWER_SYSTEM,
                )
                for s in to_sources(new_chunks):
                    sources[(s["doc_id"], s["page"])] = s

        final = self.llm.generate_json(
            f"Question: {question}\n\nCurrent answer:\n{answer}\n\n"
            "Return JSON: {\"remaining_gaps\": [\"what the documents still do not cover\"], "
            "\"suggested_research\": [\"concrete next steps: papers to find, experiments, "
            "search keywords, data to collect\"]}"
        )
        return {
            "answer": answer,
            "remaining_gaps": final.get("remaining_gaps", []),
            "suggested_research": final.get("suggested_research", []),
            "agent_steps": steps,
            "sources": list(sources.values()),
        }
