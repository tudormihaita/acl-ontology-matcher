# Error examples (final model, seed 42, test split)

Matching: max + CSLS + mutual NN, θ = 0.312 (chosen on validation). 10 random false positives (among those whose source has a test reference) and 10 random false negatives; seed 0. Scores are CSLS scores.

## False positives

| OMIM source | predicted ORDO target | score | gold ORDO target | gold score (rank) | relation |
|---|---|---|---|---|---|
| lymphedema, primary, with myelodysplasia | primary lymphedema | 0.358 | deafness-lymphedema-leukemia syndrome / emberger syndrome (+1) | -0.324 (116) | ancestor/descendant (<=3 hops) |
| au-kline syndrome / auks | neurodevelopmental disorder-craniofacial dysmorphism-cardiac defect-skeletal anomalies syndrome / au-kline syndrome | 0.591 | neurodevelopmental disorder-craniofacial dysmorphism-cardiac defect-skeletal anomalies syndrome due to a point mutation | -0.590 (3046) | parent · overlap |
| cayler cardiofacial syndrome | 22q11.2 deletion syndrome / 22q11ds (+11) | 0.410 | congenital unilateral hypoplasia of depressor anguli oris / isolated asymmetric crying facies | -0.560 (1281) | sibling |
| mayer-rokitansky-kuster-hauser syndrome / mrkh | mayer-rokitansky-küster-hauser syndrome / mrkh syndrome (+1) | 0.552 | mayer-rokitansky-küster-hauser syndrome type 1 / congenital absence of uterus and vagina (+2) | 0.135 (3) | parent · overlap |
| surfactant metabolism dysfunction, pulmonary | chronic respiratory distress with surfactant metabolism deficiency | 0.387 | hereditary pulmonary alveolar proteinosis / congenital pap (+1) | -0.211 (39) | unrelated |
| pulmonary hypertension, primary | idiopathic pulmonary arterial hypertension / ipah (+1) | 0.374 | heritable pulmonary arterial hypertension / fpah (+3) | -0.140 (22) | sibling · overlap |
| molybdenum cofactor deficiency, complementation group c / mocodc | sulfite oxidase deficiency due to molybdenum cofactor deficiency / combined deficiency of sulfite oxidase, xanthine dehydrogenase and aldehyde oxidase (+1) | 0.314 | sulfite oxidase deficiency due to molybdenum cofactor deficiency type c / combined deficiency of sulfite oxidase, xanthine dehydrogenase and aldehyde oxidase type c (+1) | 0.237 (2) | parent · overlap |
| lissencephaly 1 / lis1 | classic lissencephaly / lissencephaly type 1 | 0.432 | lissencephaly due to lis1 mutation / pafah1b1-related lissencephaly | 0.239 (2) | parent |
| brain small vessel disease | genetic cerebral small vessel disease | 0.435 | familial porencephaly | -0.411 (237) | ancestor/descendant (<=3 hops) |
| mycosis fungoides | mycosis fungoides and variants | 0.542 | classic mycosis fungoides / mycosis fungoides, alibert-bazin type | 0.377 (2) | parent |

## False positives whose source has no reference at all (249 of 340 FPs)

These OMIM classes appear in neither the validation nor the test mappings. Each such prediction counts as a false positive, although some may be correct equivalences that are missing from the references. 10 random examples:

| OMIM source | predicted ORDO target | score |
|---|---|---|
| proteinuria, low molecular weight, with hypercalciuria and nephrocalcinosis | dent disease / dent syndrome (+4) | 0.456 |
| santos syndrome | hirschsprung disease-deafness-polydactyly syndrome / hirschsprung disease-hearing loss-polydactyly syndrome (+1) | 0.317 |
| hypospadias | posterior hypospadias / hypospadias, severe form (+1) | 0.367 |
| nanophthalmos | nanophthalmos / nanophthalmia | 0.620 |
| microcephalic osteodysplastic primordial dwarfism, type 3 | microcephalic osteodysplastic primordial dwarfism types i and iii / mopd types i and iii (+3) | 0.349 |
| porokeratosis 4, disseminated superficial actinic type / porok4 | disseminated superficial actinic porokeratosis | 0.365 |
| nevus, epidermal | epidermolytic nevus / epidermal nevus with epidermolytic hyperkeratosis (+2) | 0.398 |
| pyropoikilocytosis, hereditary / hpp | hypophosphatasia / hpp (+2) | 0.345 |
| bachmann-bupp syndrome / babs | global developmental delay-alopecia-macrocephaly-facial dysmorphism-structural brain anomalies syndrome / bachmann-bupp syndrome (+1) | 0.577 |
| hyperpigmentation of eyelids | hyperpigmentation of the skin | 0.372 |

## False negatives

| OMIM source | gold ORDO target | gold score | gold rank | predicted instead |
|---|---|---|---|---|
| tylosis with esophageal cancer / toc | palmoplantar keratoderma-esophageal carcinoma syndrome / bennion-patterson syndrome (+4) | 0.132 | 1 | — (no mapping) |
| lipomatosis, multiple | familial multiple lipomatosis | 0.306 | 1 | — (no mapping) |
| hypothyroidism, congenital, nongoitrous, 4 / chng4 | isolated thyroid-stimulating hormone deficiency / isolated tsh deficiency (+1) | -0.604 | 378 | — (no mapping) |
| spastic paraplegia 7, autosomal recessive / spg7 | spastic paraplegia type 7 / spg7 | 0.266 | 1 | — (no mapping) |
| pseudohypoaldosteronism, type i, autosomal recessive / pha1b | generalized pseudohypoaldosteronism type 1 / autosomal recessive pseudohypoaldosteronism type 1 | 0.158 | 1 | — (no mapping) |
| microphthalmia, isolated, with coloboma | colobomatous microphthalmia / mac (+2) | 0.182 | 3 | isolated microphthalmia-anophthalmia-coloboma / isolated anophthalmia-microphthalmia syndrome |
| thrombophilia due to thrombomodulin defect / thph12 | thrombomodulin-related bleeding disorder / thbd-related bleeding disorder (+2) | 0.210 | 1 | — (no mapping) |
| bazex syndrome / bzx | bazex-dupré-christol syndrome / bdcs (+1) | 0.242 | 2 | bazex syndrome / acrokeratosis of bazex (+2) |
| crisponi/cold-induced sweating syndrome 1 / ciss1 | crisponi syndrome | -0.051 | 4 | — (no mapping) |
| bone marrow failure syndrome 2 / bmfs2 | pancytopenia-developmental delay syndrome / trilineage bone marrow failure-developmental delay syndrome | -0.330 | 123 | — (no mapping) |

## Error categories (test split)

| | pre-trained (CSLS+mutual) | final (CSLS+mutual) | E2 none (cosine+argmax) | E2 sibling_filtered (cosine+argmax) |
|---|---|---|---|---|
| θ | 0.177 | 0.312 | 0.940 | 0.940 |
| predictions | 3220 | 2780 | 2266 | 2259 |
| **false positives** | 774 | 340 | 214 | 207 |
| &nbsp;&nbsp;sibling | 30 | 17 | 8 | 7 |
| &nbsp;&nbsp;parent | 39 | 29 | 20 | 21 |
| &nbsp;&nbsp;child | 14 | 2 | 3 | 3 |
| &nbsp;&nbsp;ancestor/descendant (<=3 hops) | 4 | 3 | 0 | 0 |
| &nbsp;&nbsp;unrelated | 46 | 20 | 19 | 21 |
| &nbsp;&nbsp;source mapped in validation only | 49 | 20 | 21 | 21 |
| &nbsp;&nbsp;source has no reference | 592 | 249 | 143 | 134 |
| &nbsp;&nbsp;FP with gold label overlap ≥ 0.5 | 64 | 33 | 27 | 26 |
| **false negatives** | 896 | 900 | 1166 | 1165 |
| &nbsp;&nbsp;gold rank 1 (abstained) | 268 | 315 | 539 | 543 |
| &nbsp;&nbsp;gold rank 2-5 | 251 | 196 | 203 | 192 |
| &nbsp;&nbsp;gold rank 6-10 | 79 | 40 | 54 | 51 |
| &nbsp;&nbsp;gold rank >10 | 298 | 349 | 370 | 379 |
| &nbsp;&nbsp;source predicted another target | 142 | 80 | 57 | 59 |
| &nbsp;&nbsp;single-label source | 281 | 347 | 541 | 538 |
| &nbsp;&nbsp;single-label target | 218 | 258 | 338 | 338 |
