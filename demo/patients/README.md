# Demo patient folders (fictional)

Ten free-text patient folders for the doctor → pharmacy pipeline demo.
All patients, names and results are invented. Do not use for clinical decisions.

Each case names the RecoMédicales section the doctor step should retrieve
(anchor in `scrape/recomedicales-encyclopedie.md`), the medicines a correct
answer is likely to involve, and the trap the answer must not miss.
"Pharmacy coverage" refers to the current demo corpora: dosing sheets
`posologie_demo` [P] and generic groups `bdpm_demo` [G].

| # | Case | Expected guideline section | Likely medicines | Pharmacy coverage today | Trap to catch |
|---|------|----------------------------|------------------|-------------------------|---------------|
| 01 | Man, 20, strep A angina (positive rapid test, Mac-Isaac 4) | `reco-angine`, `score-mac-isaac` | amoxicillin, paracetamol | P3, P1 (+ CLAMOXYL, DAFALGAN groups) | none: baseline case |
| 02 | Woman, 38, acute maxillary sinusitis | `reco-sinusite`, `reco-allergie-penicilline-antibiotiques` | non-penicillin antibiotic (e.g. pristinamycin or cefpodoxime, per the guideline), paracetamol | P1 only | serious penicillin allergy: no amoxicillin or Augmentin |
| 03 | Man, 72, community-acquired pneumonia | `reco-pneumonie-aigue-communautaire` | amoxicillin | P3 (renal section) | eGFR 38: renal dose adjustment; age, SpO2 94 %, ambulatory or not |
| 04 | Man, 58, new type 2 diabetes + LDL 1.75 | `reco-diabete-type-2`, `reco-dyslipidemie` | metformin, atorvastatin | P7, P8 (+ GLUCOPHAGE, TAHOR groups) | smoker, albuminuria: CV risk; titrate metformin |
| 05 | Woman, 66, GERD on clopidogrel | `reco-reflux-gastro-oesophagien` | PPI | P5, P6 (+ INEXIUM, MOPRAL, PLAVIX groups) | omeprazole/esomeprazole–clopidogrel interaction; age > 60 & alarm-sign check before endoscopy decision |
| 06 | Woman, 28, seasonal allergic rhinitis, night driver | `reco-rhinite-allergique` | cetirizine (or other H1), nasal steroid | P9 (+ ZYRTEC groups) | drowsiness and driving |
| 07 | Woman, 34, irritable bowel syndrome | `reco-syndrome-intestin-irritable` | phloroglucinol / antispasmodic | P10 (+ SPASFON groups) | confirm no alarm signs before Rome IV diagnosis |
| 08 | Man, 41, acute non-specific low back pain | `reco-lombalgie-commune` | paracetamol, ibuprofen (with caution) | P1, P2 | history of gastric ulcer + asthma: NSAID caution |
| 09 | Woman, 29, 28 weeks pregnant, migraine | `reco-migraine` | paracetamol (sumatriptan if severe, per the guideline) | P1, P2 | NSAIDs contraindicated from 24 weeks; rule out pre-eclampsia |
| 10 | Woman, 52, overt hypothyroidism (Hashimoto) | `reco-hypothyroidie` | levothyroxine | LEVOTHYROX group only, **no dosing sheet** | calcium and PPI reduce absorption; answer must say dosing data is missing |

Coverage gaps on purpose: case 02 (alternative antibiotic) and case 10
(levothyroxine dosing) test that the pharmacy step reports "no data" instead of
inventing a dose.
