"""Tests for the French RCP dataset: BDPM catalog picking, RCP page parsing,
lookup by drug name and the per-patient section selection. No network."""

from __future__ import annotations

from datetime import date

import pytest

import core.pharmacy.pharmacist as pharmacist
from core.bdpm.catalog import (
    Product,
    all_substance_sets,
    matches,
    rank_references,
    same_substance,
)
from core.bdpm.rcp import parse_rcp
from core.pharmacy.rcp_store import find_rcp, patient_keywords, rcp_records

PAGE = """<html><body>
<p class=AmmAnnexeTitre1>4. DONNEES CLINIQUES</p>
<p class=AmmAnnexeTitre2>4.1. Indications thérapeutiques </p>
<p class=AmmCorpsTexte>Traitement du reflux&nbsp;gastro-oesophagien.</p>
<p class="AmmAnnexeTitre2"><a name="x"><span id='4.2.'>4.2. Posologie et mode d'administration</span></a></p>
<p class=AmmAnnexeTitre3>Posologie</p>
<p class=AmmCorpsTexte>20 mg une fois par jour.</p>
<table><tr><td><p class=AmmCorpsTexte>Adulte</p></td><td><p>20 mg</p></td></tr></table>
<p class=AmmAnnexeTitre2>4.5. Interactions</p>
<p class=AmmCorpsTexte>Clopidogrel : association déconseillée.</p>
<p class=AmmAnnexeTitre2>4.8. Effets indésirables</p>
<p class=AmmCorpsTexte>Céphalées.</p>
<p class=AmmNoticeTitre1>1. QU'EST-CE QUE</p>
<p class=AmmAnnexeTitre2>4.2. Not the RCP</p>
<p>ANSM - Mis à jour le : 25/08/2025</p>
</body></html>"""


class TestParse:
    def test_sections_tables_and_notice_cut(self):
        r = parse_rcp(PAGE)
        assert [s["num"] for s in r["sections"]] == ["4.1", "4.2", "4.5"]
        posology = r["sections"][1]
        assert posology["title"] == "Posologie et mode d'administration"
        assert (
            posology["text"]
            == "— Posologie —\n20 mg une fois par jour.\nAdulte | 20 mg"
        )
        assert "reflux gastro-oesophagien" in r["sections"][0]["text"]  # &nbsp;
        assert r["updated"] == "25/08/2025"


def _product(cis, subs, route="orale", form="comprimé", princeps=False, **kw):
    return Product(
        cis=cis,
        name=kw.get("name", f"P{cis}"),
        form=form,
        routes=(route,),
        procedure=kw.get("procedure", "Procédure nationale"),
        marketed=kw.get("marketed", True),
        authorised=kw.get("authorised", date(2000, 1, 1)),
        holder="X",
        substances=set(subs),
        princeps=princeps,
    )


class TestCatalog:
    def test_salt_tolerant_matching(self):
        assert same_substance("levothyroxine", "levothyroxine sodique")
        assert same_substance("metoclopramide", "chlorhydrate de metoclopramide")
        assert same_substance("nefopam", "nefopam (chlorhydrate de)")
        assert not same_substance("amoxicilline", "ampicilline")

    def test_exact_substance_set(self):
        combo = _product("1", {"amoxicilline", "acide clavulanique"})
        assert matches(combo, ["amoxicilline", "acide clavulanique"])
        assert not matches(combo, ["amoxicilline"])

    def test_ranking(self):
        products = {
            p.cis: p
            for p in [
                _product(
                    "1",
                    {"omeprazole"},
                    procedure="Procédure centralisée",
                    princeps=True,
                ),
                _product("2", {"omeprazole"}, name="X ENFANTS", princeps=True),
                _product("3", {"omeprazole"}, form="suspension buvable", princeps=True),
                _product(
                    "4", {"omeprazole"}, princeps=True, authorised=date(1990, 1, 1)
                ),
                _product("5", {"omeprazole"}, authorised=date(1980, 1, 1)),
                _product(
                    "6",
                    {"omeprazole"},
                    procedure="Autorisation d'importation parallèle",
                ),
                _product("7", {"omeprazole"}, route="intraveineuse", princeps=True),
                _product("8", {"omeprazole"}, marketed=False, princeps=True),
            ]
        }
        ranked = [p.cis for p in rank_references(products, ["oméprazole"])]
        assert ranked == ["4", "3", "5", "2", "1"]

    def test_decentralised_is_national(self):
        # "Procédure décentralisée" contains "centralisée" but has a BDPM RCP.
        products = {
            p.cis: p
            for p in [
                _product("1", {"rizatriptan"}, procedure="Procédure centralisée"),
                _product("2", {"rizatriptan"}, procedure="Procédure décentralisée"),
                _product("3", {"semaglutide"}, procedure="Procédure centralisée"),
            ]
        }
        assert [p.cis for p in rank_references(products, ["rizatriptan"])] == [
            "2",
            "1",
        ]
        assert [w["substances"] for w in all_substance_sets(products)] == [
            ["rizatriptan"]
        ]


ENTRIES = [
    {
        "substances": ["oméprazole"],
        "keys": ["omeprazole"],
        "route": "orale",
        "aliases": [],
        "name": "MOPRAL 20 mg",
        "cis": "1",
        "url": "https://example.org/1",
        "updated": "01/01/2025",
        "sections": [
            {"ref": "M1", "num": "4.1", "title": "Indications", "text": "RGO"},
            {"ref": "M2", "num": "4.2", "title": "Posologie", "text": "20 mg/j"},
            {
                "ref": "M3",
                "num": "4.5",
                "title": "Interactions",
                "text": "— Digoxine —\n"
                + "digoxine " * 300
                + "\n— Clopidogrel —\nAssociation déconseillée avec le clopidogrel.\n"
                + "Voir 4.4.\n"
                + "autre " * 300,
            },
            {"ref": "M4", "num": "4.6", "title": "Grossesse", "text": "Possible."},
        ],
    },
    {
        "substances": ["amoxicilline", "acide clavulanique"],
        "keys": ["amoxicilline", "acide clavulanique"],
        "route": "orale",
        "aliases": ["augmentin"],
        "name": "AUGMENTIN",
        "cis": "2",
        "url": None,
        "updated": None,
        "sections": [],
    },
    {
        "substances": ["béclométasone"],
        "keys": ["beclometasone"],
        "route": "nasale",
        "aliases": [],
        "name": "BECONASE",
        "cis": "3",
        "url": None,
        "updated": None,
        "sections": [],
    },
    {
        "substances": ["béclométasone"],
        "keys": ["beclometasone"],
        "route": "inhalée",
        "aliases": [],
        "name": "QVAR",
        "cis": "4",
        "url": None,
        "updated": None,
        "sections": [],
    },
]


class TestLookup:
    @pytest.mark.parametrize(
        "dci, name",
        [
            ("Oméprazole", "MOPRAL 20 mg"),
            ("oméprazole 20 mg", "MOPRAL 20 mg"),  # a strength is tolerated
            ("amoxicilline/acide clavulanique", "AUGMENTIN"),
            ("amoxicilline + acide clavulanique", "AUGMENTIN"),
            ("Augmentin", "AUGMENTIN"),
            ("amoxicilline", None),  # the combination is not amoxicillin
            ("béclométasone (voie nasale)", "BECONASE"),
            ("béclométasone inhalée", "QVAR"),
            ("isglt2", None),
        ],
    )
    def test_find(self, dci, name):
        e = find_rcp(dci, ENTRIES)
        assert (e and e["name"]) == name

    def test_keywords(self):
        kw = patient_keywords(
            {"patient_factors": ["DFG 38"]},
            {"current_meds": ["clopidogrel 75 mg/j"], "renal": "DFG 38", "age": 72},
        )
        assert {"clopidogrel", "clairance", "sujet age"} <= kw
        assert "75" not in kw

    def test_records_filter_long_sections_and_skip_pregnancy(self):
        recs = rcp_records(
            ENTRIES[0], {"dci": "oméprazole"}, {"current_meds": ["clopidogrel 75 mg"]}
        )
        assert [r["meta"]["ref"] for r in recs] == ["M1", "M2", "M3"]
        inter = recs[2]["text"]
        assert inter.startswith("[M3] RCP ANSM — MOPRAL 20 mg (oméprazole) — 4.5")
        assert "extraits utiles" in inter
        assert "Association déconseillée avec le clopidogrel." in inter
        assert "— Clopidogrel —" in inter and "Voir 4.4." in inter
        assert "digoxine digoxine" not in inter

    def test_pregnancy_section_when_pregnant(self):
        recs = rcp_records(ENTRIES[0], {"dci": "x"}, {"pregnancy": "28 SA"})
        assert "M4" in [r["meta"]["ref"] for r in recs]


class TestPharmacistUsesRcp:
    SHEET = {"text": "Fiche P5", "meta": {"category": "posologie", "ref": "P5"}}
    GROUP = {"text": "Groupe 1", "meta": {"group_id": 1, "title": "MOPRAL"}}

    def _retriever(self, monkeypatch):
        class R:
            def search(self, **kw):
                return [TestPharmacistUsesRcp.SHEET, TestPharmacistUsesRcp.GROUP]

        monkeypatch.setattr(pharmacist, "get_retriever", lambda: R())

    def test_rcp_replaces_demo_sheets(self, monkeypatch):
        self._retriever(monkeypatch)
        monkeypatch.setattr(pharmacist, "find_rcp", lambda d: ENTRIES[0])
        recs = pharmacist.pharmacy_records({"dci": "oméprazole"}, {})
        refs = [r["meta"].get("ref") or r["meta"].get("group_id") for r in recs]
        assert refs == ["M1", "M2", "M3", 1]
        src = pharmacist.source_record(recs[0])
        assert src["kind"] == "rcp" and src["ref"] == "M1"
        assert src["label"] == "MOPRAL 20 mg › 4.1 Indications"

    def test_no_rcp_keeps_search_results(self, monkeypatch):
        self._retriever(monkeypatch)
        monkeypatch.setattr(pharmacist, "find_rcp", lambda d: None)
        assert pharmacist.pharmacy_records({"dci": "x"}, {}) == [self.SHEET, self.GROUP]

    def test_rcp_coverage_keeps_dose(self):
        a = pharmacist.normalize_answer(
            {"coverage": "rcp", "verdict": "adapter", "dosing": "20 mg/j [M2]"}
        )
        assert (a["coverage"], a["dosing"]) == ("rcp", "20 mg/j [M2]")


def _entry(name, keys, route="orale", **kw):
    return {
        "substances": keys,
        "keys": keys,
        "route": route,
        "aliases": kw.get("aliases", []),
        "name": name,
        "sections": [],
    }


class TestLookupAtScale:
    ENTRIES = [
        _entry("LANTUS", ["insuline glargine"], "sous-cutanée"),
        _entry("UMULINE", ["insuline humaine"], "sous-cutanée"),
        _entry("HEPARINE GEL", ["heparine sodique"], "cutanée"),
        _entry("HEPARINE INJ", ["heparine sodique"], "sous-cutanée"),
        _entry("OZEMPIC", ["semaglutide"], "sous-cutanée", aliases=["ozempic"]),
    ]

    def test_closest_substance_wins(self):
        assert find_rcp("insuline glargine", self.ENTRIES)["name"] == "LANTUS"
        assert find_rcp("insuline humaine", self.ENTRIES)["name"] == "UMULINE"

    def test_subcutaneous_is_not_cutaneous(self):
        got = find_rcp("héparine (voie sous-cutanée)", self.ENTRIES)
        assert got["name"] == "HEPARINE INJ"
        assert find_rcp("héparine crème", self.ENTRIES)["name"] == "HEPARINE GEL"

    def test_brand_alias(self):
        assert find_rcp("Ozempic", self.ENTRIES)["name"] == "OZEMPIC"


EMA_TEXT = """ANNEXE I
RÉSUMÉ DES CARACTÉRISTIQUES DU PRODUIT
1. DÉNOMINATION DU MÉDICAMENT
4.1 Indications thérapeutiques
Diabète de type 2 insuffisamment
contrôlé, en complément d'un régime.
 
4.2 Posologie et mode d'administration
Posologie
 
La dose initiale est de 0,25 mg une fois
par semaine (voir rubrique
4.4).
5
4.3 Contre-indications
Hypersensibilité.
4.8 Effets indésirables
Nausées.
5. PROPRIÉTÉS PHARMACOLOGIQUES
"""


class TestEmaParse:
    def test_sections_joined_and_cut(self):
        from core.bdpm.ema import ema_slug, parse_smpc

        secs = parse_smpc(EMA_TEXT)["sections"]
        assert [s["num"] for s in secs] == ["4.1", "4.2", "4.3"]
        assert secs[0]["text"] == (
            "Diabète de type 2 insuffisamment contrôlé, en complément d'un régime."
        )
        # wrapped lines joined, page number "5" dropped, "4.4)." not a heading
        assert secs[1]["text"] == (
            "Posologie\nLa dose initiale est de 0,25 mg une fois par semaine "
            "(voir rubrique 4.4)."
        )
        assert ema_slug(
            "https://www.ema.europa.eu/en/medicines/human/EPAR/ozempic"
        ) == ("ozempic")

    def test_second_rcp_ignored(self):
        from core.bdpm.ema import parse_smpc

        twice = EMA_TEXT.replace(
            "5. PROPRIÉTÉS", "4.1 Indications thérapeutiques\nAutre"
        )
        assert len(parse_smpc(twice)["sections"]) == 3
