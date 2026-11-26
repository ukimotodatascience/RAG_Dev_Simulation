"""貸与物の返却期限とアカウント無効化時点の根拠付き回答。"""

import re
from collections.abc import Sequence

from rag.retriever import RetrievedChunk


def extract_items(question: str) -> list[tuple[str, str, str]]:
    """対象者と手続きが判別できる質問だけを項目に分ける。"""
    body = re.sub(r"(?:を教えてください|は)?[。？?]?$", "", question.strip())
    # 貸与物の並びを含むので、各項目の終端に続く接続詞だけで切る。
    clauses = re.split(r"(?<=期限)と、?|(?<=時点)と、?", body)
    if len(clauses) > 2:
        return []
    parsed = []
    for clause in clauses:
        match = re.fullmatch(
            r"(?:(退職|休職)者の)?(貸与端末と入館証の返却期限|入館証と貸与端末の返却期限|アカウントの無効化時点)",
            clause,
        )
        if match is None:
            return []
        action = "返却" if match[2].endswith("返却期限") else "無効化"
        parsed.append((match[1], action, match[2]))
    explicit_events = {event for event, _, _ in parsed if event}
    if len({action for _, action, _ in parsed}) != len(parsed):
        return []
    items = []
    for explicit_event, action, phrase in parsed:
        if explicit_event is None and len(explicit_events) != 1:
            return []
        event = explicit_event or next(iter(explicit_events))
        if action == "返却":
            subquestion = event + "者は" + phrase.removesuffix("の返却期限") + "をいつまでに返却しますか。"
        else:
            subquestion = event + "者のアカウントの無効化時点はいつですか。"
        items.append((event, action, subquestion))
    return items


def extract_statement(
    chunks: Sequence[RetrievedChunk], event: str, action: str,
) -> tuple[str, list[str]] | None:
    """該当する規程に一意の記載があれば、期限の原文と出典を返す。"""
    statements: dict[str, list[str]] = {}
    for chunk in chunks:
        for line in re.split(r"[。\n]+", chunk.text):
            line = line.strip().lstrip("・")
            if action == "返却":
                if event != "退職" or chunk.document_id != "HR-019":
                    continue
                match = re.fullmatch(r"(.+までに貸与端末・入館証を返却)(?:し、.+|する)", line)
                statement = match[1] + "する" if match else None
            else:
                if chunk.document_id != "IT-002":
                    continue
                pattern = event + r"(?:時|者は).+時点でアカウントを無効化する"
                statement = line if re.fullmatch(pattern, line) else None
            if statement:
                statements.setdefault(statement, []).append(chunk.chunk_id)
    if len(statements) != 1:
        return None
    statement, citations = next(iter(statements.items()))
    return statement + "。", citations
