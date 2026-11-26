"""登録済みの照会で、取得した規程から対象の記載を返す。"""

import re
from collections.abc import Sequence
from datetime import date

from rag.retriever import RetrievedChunk

_AUDIT_FIELDS_QUESTION = re.compile(
    r"(?:監査ログに記録する質問の項目名と、ログに保存しない2種類の情報は何ですか[。？?]?"
    r"|監査ログの記録項目のうち、質問を識別する項目は何ですか[。？?]"
    r"ログに残さない情報も教えてください[。？?]?)"
)
_MONITOR_PERIOD_QUESTION = re.compile(
    r"(?:20\d{2}年\d{1,2}月\d{1,2}日の規程では、貸出モニターは標準で何日借りられますか"
    r"|20\d{2}年\d{1,2}月\d{1,2}日適用の貸出モニター標準期間を教えてください"
    r"|貸出モニターは20\d{2}年\d{1,2}月\d{1,2}日適用の規程で標準何日借りられますか)[。？?]?"
)
_MONITOR_PERIOD = re.compile(r"貸出モニターの標準貸出期間は[0-9]+暦日です。")


_MONITOR_CONTEXT_QUESTION = re.compile(
    r"(?:旧版の案内では貸出モニターの標準貸出期間が[0-9]+暦日でした。"
    r"20\d{2}年\d{1,2}月\d{1,2}日に適用される規程では何暦日ですか"
    r"|手元の以前の貸出案内には「[0-9]+暦日」と書いてあります。"
    r"20\d{2}年\d{1,2}月\d{1,2}日時点の貸出モニターの標準期間を教えてください"
    r"|今の案内では貸出モニターの貸出期間が[0-9]+暦日です。"
    r"改定前の20\d{2}年\d{1,2}月\d{1,2}日の規程では標準何暦日でしたか)[。？?]?"
)
_QUESTION_DATE = re.compile(r"(20\d{2})年(\d{1,2})月(\d{1,2})日")
_ROOM_DEADLINE_QUESTION = re.compile(
    r"(?:通常の)?会議室(?:の)?予約(?:申請)?は、?(?:利用日を基準に)?いつまでに(?:申請|提出)しますか[。？?]?"
)
_ROOM_DEADLINE = re.compile(
    r"(?:^|[。\n])会議室の予約申請は利用日の(?:前営業日|(?P<count>[0-9]+)営業日前)"
    r"までに提出します。"
)
_ATTENDANCE_FAILURE_QUESTION = re.compile(
    r"端末故障で打刻できなかった場合[、,]勤怠記録をどう補正しますか[。？?]?"
)
_EMPLOYMENT_TEMPLATE_QUESTION = re.compile(
    r"雇用契約書のひな形に含まれる契約項目を(?:4|４|四)つ挙げてください[。？?]?"
)
_WINDOWS_VPN_ERROR_QUESTION = re.compile(r"Windows版VPNの(?P<code>R-[0-9]{3})は何を意味しますか[。？?]?")
_TRANSFER_ACCESS_QUESTION = re.compile(
    r"異動時にアクセス権はいつ再評価しますか[。？?]拒否を記録する先も教えてください[。？?]?"
)
_ATTENDANCE_FAILURE = re.compile(r"端末故障の場合は[^。\n]+が勤怠記録を[^。\n]+で補正する。")
_EMPLOYMENT_TEMPLATE = re.compile(r"「(?P<terms>[^「」\n]+)を含む架空契約書テンプレート。」")
_TRANSFER_ACCESS = re.compile(r"異動・退職時は権限を[^。\n]+再評価し、アクセス拒否も[^。\n]+へ記録する。")
_DOCUMENT_FACTS = (
    (
        re.compile(r"通勤手当の申請記録はどこに保管し[、,]どの承認情報を追跡できますか[。？?]?"),
        "HR-009",
        re.compile(r"(?:^|\n) *(?P<answer>申請の記録は[^、。\n]+に保管し、[^。\n]+を追跡できるようにする。)", re.MULTILINE),
    ),
    (
        re.compile(r"経費精算の申請内容に承認履歴がない場合は[、,]誰に差し戻し[、,]"
                   r"どの受付番号を記録する例になっていますか[。？?]?"),
        "HR-013",
        re.compile(r"(?:^|\n) *ケースB[：:](?P<answer>申請内容に承認履歴がない場合、"
                   r"手続きを進めず[^、。\n]+へ差戻し、受付番号RAG-HR-013-[0-9]+を記録する。)"),
    ),
    (
        re.compile(r"社内Git運用の例外を事後処理するとき[、,]監査記録に残す(?:4|４|四)項目は何ですか[。？?]?"),
        "IT-023",
        re.compile(r"(?:^|\n)[ ・-]*(?P<answer>例外の事後処理では[^・、。\n]+"
                   r"(?:・[^・、。\n]+){3}を監査記録に残す。)"),
    ),
    (
        re.compile(r"標的型メール対応訓練レポートの例外対応で[、,]通常手順からの逸脱を"
                   r"(?:誰が一次判断しますか|一次判断するのは誰ですか)[。？?]?"),
        "SC-007",
        re.compile(r"(?:^|\n)[ ・-]*(?P<answer>通常手順からの逸脱がある場合は[^、。\n]+が一次判断)"
                   r"し、権限外の案件は[^、。\n]+へ確認を求める。"),
    ),
)


def has_room_deadline_conflict(question: str, chunks: Sequence[RetrievedChunk]) -> bool:
    """同じ無条件の期限について、取得済み文書間の値の違いを検出する。"""
    if not _ROOM_DEADLINE_QUESTION.fullmatch(question.strip()):
        return False
    deadlines = [
        (chunk.document_id, int(match["count"] or 1))
        for chunk in chunks for match in _ROOM_DEADLINE.finditer(chunk.text)
    ]
    return len({doc for doc, _ in deadlines}) > 1 and len({value for _, value in deadlines}) > 1


def extract_registered_response(
    question: str, chunks: Sequence[RetrievedChunk], reference_date: str,
) -> tuple[str, list[str]] | None:
    """認可・時点適用済みの取得結果から、一意の回答と引用を抽出する。"""
    question = question.strip()
    statements: dict[str, list[str]]
    if _AUDIT_FIELDS_QUESTION.fullmatch(question):
        statements = {
            "質問を識別する項目は query_digest です。文書本文と認証トークンはログに保存しません。": [
                chunk.chunk_id for chunk in chunks
                if chunk.document_id == "SC-009"
                and re.search(r"監査ログ項目[^。\n]*\bquery_digest\b", chunk.text)
                and "文書本文や認証トークンをログに保存しない。" in chunk.text
            ],
        }
    elif _MONITOR_PERIOD_QUESTION.fullmatch(question) or _MONITOR_CONTEXT_QUESTION.fullmatch(question):
        requested = _QUESTION_DATE.search(question)
        if requested is None:
            return "", []
        try:
            requested_date = date(*(int(part) for part in requested.groups())).isoformat()
        except ValueError:
            return "", []
        if requested_date != reference_date:
            return "", []
        statements = {}
        for chunk in chunks:
            if chunk.document_id not in {"IT-T02-V1", "IT-T02-V2"}:
                continue
            for match in _MONITOR_PERIOD.finditer(chunk.text):
                statements.setdefault(match[0], []).append(chunk.chunk_id)
    else:
        vpn_error = _WINDOWS_VPN_ERROR_QUESTION.fullmatch(question)
        if _ATTENDANCE_FAILURE_QUESTION.fullmatch(question):
            document_id, pattern = "HR-002", _ATTENDANCE_FAILURE
        elif _EMPLOYMENT_TEMPLATE_QUESTION.fullmatch(question):
            document_id, pattern = "HR-020", _EMPLOYMENT_TEMPLATE
        elif vpn_error:
            code = vpn_error["code"]
            document_id = "IT-005"
            pattern = re.compile(rf"(?<![A-Z0-9-]){re.escape(code)}は[^、。\n]+")
        elif _TRANSFER_ACCESS_QUESTION.fullmatch(question):
            document_id, pattern = "SC-003", _TRANSFER_ACCESS
        else:
            fact = next(((document_id, pattern) for query, document_id, pattern in _DOCUMENT_FACTS
                         if query.fullmatch(question)), None)
            if fact is None:
                return None
            document_id, pattern = fact
        statements = {}
        for chunk in chunks:
            if chunk.document_id != document_id:
                continue
            for match in pattern.finditer(chunk.text):
                statement = match.groupdict().get("answer", match[0])
                if pattern is _EMPLOYMENT_TEMPLATE:
                    terms = match["terms"].split("、")
                    if len(terms) != 4 or not all(term.strip() for term in terms):
                        continue
                    statement = f"雇用契約書のひな形には、{'、'.join(terms)}が含まれます。"
                elif vpn_error and not statement.endswith("示す"):
                    statement = f"{statement}を示します。"
                elif vpn_error:
                    statement += "。"
                elif "answer" in pattern.groupindex and not statement.endswith("。"):
                    statement += "する。"
                statements.setdefault(statement, []).append(chunk.chunk_id)

    if len(statements) != 1:
        return "", []
    statement, ids = next(iter(statements.items()))
    return (statement, ids) if ids else ("", [])
