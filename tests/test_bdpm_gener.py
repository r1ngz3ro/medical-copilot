"""Unit tests for core/bdpm/gener.py — the BDPM generic-groups parser."""

from __future__ import annotations

import pytest

from core.bdpm.gener import parse_gener

LABEL_914 = (
    "ATORVASTATINE CALCIQUE TRIHYDRATEE équivalant à 20 mg ATORVASTATINE"
    "  - TAHOR 20 mg, comprimé pelliculé."
)


def _write(tmp_path, rows: list[str]):
    """Write rows exactly like the source file: Latin-1, CRLF."""
    p = tmp_path / "gener.txt"
    p.write_bytes(("\r\n".join(rows) + "\r\n").encode("latin-1"))
    return p


@pytest.fixture
def sample(tmp_path):
    return _write(
        tmp_path,
        [
            f"914\t{LABEL_914}\t63998110\t0\t2",
            f"914\t{LABEL_914}\t69902323\t0\t1",
            f"914\t{LABEL_914}\t63702593\t1\t3",
            f"914\t{LABEL_914}\t64308092\t4\t4",
            "1\tCIMETIDINE 200 mg - TAGAMET 200 mg, comprimé pelliculé\t65383183\t0\t1",
        ],
    )


class TestParseGener:
    def test_groups_rows_in_file_order(self, sample):
        groups = parse_gener(sample)
        assert [g.group_id for g in groups] == [914, 1]
        assert len(groups[0].members) == 4

    def test_decodes_latin1_accents(self, sample):
        assert "équivalant" in parse_gener(sample)[0].label

    def test_cis_by_type_respects_sort_order(self, sample):
        g = parse_gener(sample)[0]
        assert g.cis_by_type(0) == ["69902323", "63998110"]
        assert g.cis_by_type(1) == ["63702593"]
        assert g.cis_by_type(4) == ["64308092"]
        assert g.cis_by_type(2) == []

    def test_to_text_lists_sections_with_counts(self, sample):
        text = parse_gener(sample)[0].to_text()
        assert text.startswith("Groupe générique n°914\nLibellé : ATORVASTATINE")
        assert "Princeps (médicament de référence) (2) : CIS 69902323, 63998110" in text
        assert "Génériques (1) : CIS 63702593" in text
        assert "Génériques substituables (1) : CIS 64308092" in text
        assert "complémentarité" not in text  # empty sections are omitted

    def test_chunk_id(self, sample):
        assert parse_gener(sample)[0].chunk_id == "group_914"

    def test_blank_lines_ignored(self, tmp_path):
        p = _write(tmp_path, ["", "1\tX - Y\t1\t0\t1", ""])
        assert len(parse_gener(p)) == 1

    @pytest.mark.parametrize(
        "row, msg",
        [
            ("1\tX\t123\t0", "expected 5 columns"),
            ("a\tX\t123\t0\t1", "non-numeric"),
            ("1\tX\t123\t3\t1", "unknown generic type"),
        ],
    )
    def test_malformed_rows_raise(self, tmp_path, row, msg):
        with pytest.raises(ValueError, match=msg):
            parse_gener(_write(tmp_path, [row]))

    def test_conflicting_label_raises(self, tmp_path):
        p = _write(tmp_path, ["1\tA\t1\t0\t1", "1\tB\t2\t1\t2"])
        with pytest.raises(ValueError, match="two labels"):
            parse_gener(p)
