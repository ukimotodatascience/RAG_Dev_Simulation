"""金額とその単位・税区分が同じ根拠に記載されているかを照合する。"""

import re
from unicodedata import normalize

_AMOUNT = re.compile(r"(?<![0-9,])(?P<amount>[0-9]+(?:,[0-9]{3})*)\s*円(?![0-9])")
_TAX = r"(?:税込(?:み)?|税抜(?:き)?)"
_UNIT = r"(?:泊|月|年|日|人|件|回|台)"


def qualified_amounts(text: str) -> set[tuple[int, str | None, str | None]]:
    """金額に隣接する税区分と、金額が対象とする単位を正規化する。"""
    text = normalize("NFKC", text)
    claims = set()
    for match in _AMOUNT.finditer(text):
        before = text[max(0, match.start() - 32):match.start()]
        after = text[match.end():match.end() + 24]
        tax_before = re.search(rf"({_TAX})\s*$", before)
        unit_after = re.match(rf"\s*(?:/\s*|毎)({_UNIT})", after)
        tax_after = re.match(rf"\s*\(\s*({_TAX})\s*\)", after[unit_after.end():] if unit_after else after)
        tax_match = tax_before or tax_after
        tax = tax_match[1][:2] if tax_match else None
        unit_before = re.search(
            rf"(?:1|一)({_UNIT})(?:あたり|当たり)(?:の上限)?[は：:\s]*{_TAX}?\s*$", before,
        )
        periodic_prefix = re.search(rf"(?<!\d)(月|年)(?:額)?[は：:\s]*{_TAX}?\s*$", before)
        unit_match = unit_after or unit_before or periodic_prefix
        unit = unit_match[1] if unit_match else None
        if tax or unit:
            claims.add((int(match["amount"].replace(",", "")), tax, unit))
    return claims


def supports_amount(text: str, claim: tuple[int, str | None, str | None]) -> bool:
    """同じ金額に、質問で断定した税区分と単位が記載されていることを確認する。"""
    amount, tax, unit = claim
    return any(
        value == amount and (tax is None or source_tax == tax) and (unit is None or source_unit == unit)
        for value, source_tax, source_unit in qualified_amounts(text)
    )
