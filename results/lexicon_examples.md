# Internal lexicon: examples

Built exactly as in training (`lex.rule_scope: pooled`, comma inversion on, min rule count 20).

## OMIM

8219 variants for 5197 classes ({'rule': 4980, 'table': 3239}); single-label classes with a variant: 1468 / 3208.

Mined rewrite rules (pooled over both ontologies):

| rule | count | example synonym pair |
|---|---|---|
| `sub:deletion<->monosomy` | 137 | autosomal monosomy ↔ autosomal deletion |
| `sub:duplication<->trisomy` | 123 | non-distal trisomy 10q ↔ non-distal duplication 10q |
| `sub:glycogenosis<->gsd` | 78 | gsd due to muscle and heart glycogen synthase deficiency ↔ glycogenosis due to muscle and heart glycogen synthase deficiency |
| `sub:familial<->hereditary` | 53 | pure hereditary spastic paraplegia ↔ pure familial spastic paraplegia |
| `del:syndrome` | 46 | sotos syndrome ↔ sotos |
| `del:chromosome` | 38 | mosaic trisomy 3 ↔ mosaic trisomy chromosome 3 |
| `sub:distal<->telomeric` | 38 | distal 15q deletion syndrome ↔ telomeric 15q deletion syndrome |
| `sub:hyperkeratosis<->keratoderma` | 36 | autosomal dominant palmoplantar keratoderma and congenital alopecia ↔ autosomal dominant palmoplantar hyperkeratosis and congenital alopecia |
| `sub:acidemia<->aciduria` | 25 | 2-hydroxyglutaric aciduria ↔ 2-hydroxyglutaric acidemia |
| `sub:disease<->syndrome` | 23 | kuskokwim syndrome ↔ kuskokwim disease |
| `sub:neurosensory<->sensorineural` | 20 | sensorineural deafness with dilated cardiomyopathy ↔ neurosensory deafness with dilated cardiomyopathy |

**comma inversion / numerals / spelling (table)** (3239):

- aortic aneurysm, familial thoracic 2 → *familial thoracic aortic aneurysm 2*
- erythrocytosis, familial → *familial erythrocytosis*
- fanconi anemia, complementation group 1 → *fanconi anemia, complementation group i*
- preauricular fistulae, congenital → *congenital preauricular fistulae*
- mental retardation, x-linked 92 → *x-linked mental retardation 92*

**rewrite rule** (4980):

- fraser syndrome 3 → *fraser disease 3* `(rule:sub:disease<->syndrome)`
- joubert syndrome 26 → *joubert 26* `(rule:del:syndrome)`
- hermansky-pudlak syndrome 9 → *hermansky-pudlak 9* `(rule:del:syndrome)`
- nablus mask-like facial syndrome → *nablus mask-like facial* `(rule:del:syndrome)`
- zimmermann-laband syndrome 2 → *zimmermann-laband 2* `(rule:del:syndrome)`

## ORDO

14833 variants for 5131 classes ({'rule': 12613, 'table': 1853, 'abbrev': 367}); single-label classes with a variant: 1344 / 3575.

**abbreviation** (367):

- gaucher disease → *gd* `(abbrev)`
- pseudopseudohypoparathyroidism → *pphp* `(abbrev)`
- benign concentric annular macular dystrophy → *bcamd* `(abbrev)`
- monomelic amyotrophy → *ma* `(abbrev)`
- cutis laxa → *cl* `(abbrev)`

**comma inversion / numerals / spelling (table)** (1853):

- orofaciodigital syndrome type 2 → *orofaciodigital syndrome type ii*
- fetal valproic acid syndrome → *foetal valproic acid syndrome*
- mixed-type autoimmune hemolytic anemia → *mixed-type autoimmune haemolytic anemia*
- pontocerebellar hypoplasia type 6 → *pontocerebellar hypoplasia type vi*
- aih type 1 → *aih type i*

**rewrite rule** (12613):

- distal monosomy 7q11.23 → *telomeric monosomy 7q11.23* `(rule:sub:distal<->telomeric)`
- interstitial lung disease due to surfactant protein c deficiency → *interstitial lung syndrome due to surfactant protein c deficiency* `(rule:sub:disease<->syndrome)`
- hearing loss-hypogonadism syndrome → *hearing loss-hypogonadism* `(rule:del:syndrome)`
- nephrotic syndrome without extrarenal manifestations → *nephrotic disease without extrarenal manifestations* `(rule:sub:disease<->syndrome)`
- ectropion inferior-cleft lip and/or palate syndrome → *ectropion inferior-cleft lip and/or palate* `(rule:del:syndrome)`

## Test gold pairs gained / lost when adding `lex`

`syn` vs `syn_lex`, both with cosine + argmax and θ chosen on validation (0.94 / 0.94): 1439 vs 1409 true positives; **3 gained, 33 lost** (description only, nothing was chosen on test).

Reading: 3 of the 3 gained pairs score ≥ 0.999 under *both* models, i.e. they are exact-label ties broken differently by argmax, not an effect of `lex`. The lost pairs are a real effect: their cosine drops from 0.949 (syn) to 0.929 (syn_lex), just below the same validation θ. Adding variants compresses the top of the score range for near-exact matches.

**Gained** (3 random):

| OMIM | ORDO | syn score | syn_lex score |
|---|---|---|---|
| muscular dystrophy, becker type / bmd | becker muscular dystrophy / bmd (+1) | 1.000 | 1.000 |
| stiff-person syndrome / sps | stiff person spectrum disorder / moersch-woltman syndrome (+3) | 1.000 | 1.000 |
| tibial muscular dystrophy, tardive / tmd | tibial muscular dystrophy / distal myopathy, udd type (+4) | 1.000 | 1.000 |

**Lost** (8 random):

| OMIM | ORDO | syn score | syn_lex score |
|---|---|---|---|
| ceroid lipofuscinosis, neuronal, 7 / cln7 | cln7 disease | 0.949 | 0.931 |
| mandibular hypoplasia, deafness, progeroid features, and lipodystrophy syndrome / mdpl | mandibular hypoplasia-deafness-progeroid features-lipodystrophy syndrome / mdp syndrome (+2) | 0.960 | 0.927 |
| north american indian childhood cirrhosis / naic | hereditary north american indian childhood cirrhosis | 0.948 | 0.938 |
| brachydactyly-nystagmus-cerebellar ataxia | brachydactyly-nystagmus-cerebellar ataxia syndrome / biemond syndrome | 0.958 | 0.921 |
| intellectual developmental disorder, x-linked, syndromic, stocco dos santos type / sdsx | x-linked intellectual disability, stocco dos santos type | 0.942 | 0.924 |
| ceroid lipofuscinosis, neuronal, 8 / cln8 | cln8 disease | 0.952 | 0.928 |
| hypoparathyroidism-retardation-dysmorphism syndrome / hrds | sanjad-sakati syndrome / hrd syndrome (+4) | 0.944 | 0.925 |
| osteopetrosis, autosomal dominant 1 / opta1 | autosomal dominant osteopetrosis type 1 | 0.945 | 0.919 |
