"""Parser for the BDPM generic-groups file (CIS_GENER_bdpm.txt).

Source: Base de Données Publique des Médicaments (ANSM). One row per
(group, medicine) pair, tab-separated, Latin-1 encoded, CRLF line endings:

    group_id \t group_label \t CIS \t generic_type \t sort_order

group_label reads "<active substance(s) + dose> - <princeps name(s)>, <form>".
The file carries no per-medicine name, only CIS codes; the princeps
(reference) names appear inside the group label.

Each group becomes one retrievable record: the group is the natural unit
for every question this data can answer ("what are the generics of X",
"which is the princeps", "is CIS n substitutable").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# generic_type codes, per the BDPM file-format specification
TYPE_LABELS = {
    0: "princeps",
    1: "générique",
    2: "générique par complémentarité posologique",
    4: "générique substituable",
}

# Plural section headings used in the record text, in display order
_SECTION_TITLES = {
    0: "Princeps (médicament de référence)",
    1: "Génériques",
    2: "Génériques par complémentarité posologique",
    4: "Génériques substituables",
}


@dataclass(frozen=True)
class Member:
    cis: str
    generic_type: int
    sort_order: int


@dataclass
class GenericGroup:
    group_id: int
    label: str
    members: list[Member] = field(default_factory=list)

    def cis_by_type(self, generic_type: int) -> list[str]:
        return [
            m.cis
            for m in sorted(self.members, key=lambda m: m.sort_order)
            if m.generic_type == generic_type
        ]

    @property
    def chunk_id(self) -> str:
        return f"group_{self.group_id}"

    def to_text(self) -> str:
        """Render the group as the self-contained text the LLM and BM25 see."""
        lines = [
            f"Groupe générique n°{self.group_id}",
            f"Libellé : {self.label}",
        ]
        for generic_type, title in _SECTION_TITLES.items():
            cis = self.cis_by_type(generic_type)
            if cis:
                lines.append(f"{title} ({len(cis)}) : CIS {', '.join(cis)}")
        return "\n".join(lines)


def parse_gener(path: str | Path) -> list[GenericGroup]:
    """Parse CIS_GENER_bdpm.txt into groups, in file order.

    Raises ValueError on a malformed row (wrong column count, non-numeric
    ids, unknown type, or a group whose label changes between rows) rather
    than silently indexing bad data.
    """
    groups: dict[int, GenericGroup] = {}
    with open(path, encoding="latin-1", newline="") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.rstrip("\r\n")
            if not line.strip():
                continue
            cols = line.split("\t")
            if len(cols) != 5:
                raise ValueError(f"line {lineno}: expected 5 columns, got {len(cols)}")
            gid_s, label, cis, type_s, order_s = (c.strip() for c in cols)
            try:
                gid, gtype, order = int(gid_s), int(type_s), int(order_s)
            except ValueError as e:
                raise ValueError(f"line {lineno}: non-numeric field ({e})") from None
            if gtype not in TYPE_LABELS:
                raise ValueError(f"line {lineno}: unknown generic type {gtype}")

            group = groups.get(gid)
            if group is None:
                group = groups[gid] = GenericGroup(group_id=gid, label=label)
            elif group.label != label:
                raise ValueError(f"line {lineno}: group {gid} has two labels")
            group.members.append(Member(cis=cis, generic_type=gtype, sort_order=order))
    return list(groups.values())
