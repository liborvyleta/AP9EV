# Úkol 6 — Porovnání GA, DE, PSO a SOMA na funkcích GNBG f11, f13 a f16

## 1. Zadání
Porovnat naprogramované algoritmy **GA (real-valued), DE (všechny verze), PSO (všechny verze), SOMA (všechny
verze)** na třech individuálně přidělených funkcích benchmarku GNBG. Každý algoritmus optimalizuje každou
funkci **31×**; běh končí po **500 000** ohodnoceních (f1–f15), resp. **1 000 000** (f16–f24), **nebo** při
rozdílu od optima menším než **10⁻⁸**. Vyhodnocení: průměr, směrodatná odchylka, medián, minimum a
maximum (3 funkce × 10 algoritmů řádků). Bonus: grafy průměrného vývoje nejlepšího řešení podle počtu
ohodnocení.

**Přidělené funkce:** GNBG-f11, GNBG-f13, GNBG-f16 (součet čísel 40).

**Provedení experimentu.** Zadání upozorňuje, že výpočet poběží dlouho, a tak byl také proveden: experiment
proběhl **celý, přesně podle zadání, a to dvakrát**:

1. **s původní třídou `GNBG` z referenčního repozitáře** (bez zkracování, bez úprav): všech 930 běhů
   (3 funkce × 10 algoritmů × 31 běhů) se skutečným limitem 500 000 / 1 000 000 FES a prahem 10⁻⁸, souvislý běh
   **17,7 hodiny** na 8 procesech (`results_reference/`, [experiment_log_reference.txt](experiment_log_reference.txt)),
2. **s vektorizovanou implementací téhož vzorce** (optimalizace výpočtu, 11,4 min; `results/`), z níž pocházejí
   tabulky a grafy.

Obě provedení jsou porovnána v kapitole 3.5: 899 z 930 běhů vyšlo shodně, počty dosažení prahu jsou stejné ve všech
30 dvojicích a pořadí algoritmů se nezměnilo.

| Funkce | Dimenze | Komponent | Meze | Rozpočet FES | Optimum |
|--------|---------|-----------|------------|--------------|---------|
| f11 | 30 | 1 | [−100, 100] | 500 000 | −118,0754 |
| f13 | 30 | 1 | [−100, 100] | 500 000 | −216,7277 |
| f16 | 30 | 5 | [−100, 100] | 1 000 000 | −5 000 |

Zdroj benchmarku: <https://github.com/TBU-AILab/LLMdesignedEA-comp/tree/main/codes/GNBG-Python>
(Yazdani, Omidvar, Yazdani, Deb, Gandomi: *GNBG*, arXiv:2312.07083; Gandomi, Yazdani, Omidvar, Deb:
*GNBG-Generated Test Suite…*, arXiv:2312.07034).

## 2. Algoritmy (10 řádků na funkci)
Algoritmy a jejich parametry jsou převzaty z dřívějších úkolů; změnila se jen dimenze a meze (D = 30,
[−100, 100]) a ukončení.

| # | Algoritmus | Původ | Parametry |
|---|------------|-------|-----------|
| 1 | GA (real, Gauss) | Úkol 2, varianta Real-Gauss | NP = 50, elitismus 10 %, pořadová selekce, 1bodové křížení (p = 0,9), Gaussova mutace genu (p = 0,1, σ = 0,05 · šířka oblasti) |
| 2 | DE/rand/1/bin | Úkol 3 | NP = 50, F = 0,5, CR = 0,8 |
| 3 | DE/best/1/bin | Úkol 3 | NP = 50, F = 0,5, CR = 0,8 |
| 4 | jDE | Úkol 3 | NP = 50, F_init = 0,5 (F ∈ [0,1; 0,9]), CR_init = 0,9, τ₁ = τ₂ = 0,1 |
| 5 | PSO-1 | Úkol 4 | NP = 50, w lineárně 0,8 → 0,3, c₁ = c₂ = 2, hvězda |
| 6 | PSO-2 | Úkol 4 | NP = 50, w = 0,7, c₁ = c₂ = 1,49618, hvězda |
| 7 | PSO-3 | Úkol 4 | NP = 50, w = 0,7, c₁ = c₂ = 1,49618, kruh N = 3 |
| 8 | SOMA All-To-Best | Úkol 5 | NP = 25, PathLength 3, Step 0,11, PRT 0,3 |
| 9 | SOMA All-To-Random | Úkol 5 | NP = 25, PathLength 3, Step 0,11, PRT 0,3 |
| 10 | SOMA All-To-All | Úkol 5 | NP = 10, PathLength 3, Step 0,11, PRT 0,3 |

Výklad „všechny verze": DE = 3 varianty z Úkolu 3, PSO = 3 varianty ze zadání Úkolu 4 (doplňkovou variantu
kruh N = 1 jsem nepoužil, aby vyšlo přesně 10 algoritmů), SOMA = 3 strategie z Úkolu 5. U GA jsem z Úkolu 2
vybral variantu Real-Gauss (jediná real-valued varianta s lokální mutací; Real-Uniform nemutuje lokálně).
Parametry jsem pro D = 30 **neladil**; je to záměrně jedno nastavení ze starých úkolů (viz omezení v 7).

Pravidla pro meze (stejná jako v původních úkolech): DE přegeneruje souřadnici mimo meze náhodně uvnitř oblasti,
GA ořezává mutaci na meze, PSO nechá částici vylétnout, ale mimo oblast ji **neohodnocuje**, SOMA přegeneruje
složku bodu cesty uvnitř oblasti. Žádný algoritmus tedy neohodnotí bod mimo [−100, 100].

## 3. Implementace
| Soubor | Obsah |
|--------|-------|
| [gnbg.py](gnbg.py) | vektorizovaná funkce GNBG + třída `Run` (počítání FES, zastavení, historie) |
| [algorithms.py](algorithms.py) | 10 algoritmů nad rozhraním `Run` |
| [run_experiment.py](run_experiment.py) | spuštění experimentu paralelně, výsledek každého běhu zvlášť |
| [analyze.py](analyze.py) | tabulky, surová data, grafy |
| [self_check.py](self_check.py) | kontroly funkčnosti (běží před každým experimentem) |
| [convert_instances.py](convert_instances.py), [verify_gnbg.py](verify_gnbg.py) | převod `.mat` → `.npz`, ověření proti referenčnímu kódu |
| `instances/f11.npz, f13.npz, f16.npz` | parametry přidělených instancí (z originálních `.mat`) |
| [audit/](audit/) | skripty nezávislého ověření a jejich výstupy (viz 3.4) |
| `results/` | 930 výsledků jednotlivých běhů s vektorizovanou funkcí (`results/f<N>/<algoritmus>/run_XX.npz`) |
| [reference_gnbg.py](reference_gnbg.py) | **původní třída `GNBG`** z referenčního repozitáře (doslovná kopie) a její napojení na experiment |
| `results_reference/`, [experiment_log_reference.txt](experiment_log_reference.txt) | 930 výsledků téhož experimentu s původní třídou GNBG (viz 3.5) |
| [statistics_reference.csv](statistics_reference.csv), [comparison_reference_vs_vectorized.csv](comparison_reference_vs_vectorized.csv) | statistiky z původní třídy a porovnání obou způsobů |

### 3.1 Vektorizovaný GNBG (důležitá odchylka od referenčního kódu)
Referenční `GNBG.fitness()` ohodnocuje body smyčkou v Pythonu po jednom (měřeno 40 µs/bod na f1, 195 µs/bod
na f16). Odhad (bez režie algoritmů): 31 × 10 běhů na funkci typu f1 s 500 000 FES by trval přibližně 2 hodiny,
na funkci typu f16 s 1 000 000 FES přibližně 17 hodin. Proto jsem napsal **vlastní vektorizovanou implementaci stejného vzorce**
(celou dávku bodů najednou). Benchmark tím nemění svůj předpis; shodu s referencí ověřuje
[verify_gnbg.py](verify_gnbg.py) (výstup v [verify_gnbg_output.txt](verify_gnbg_output.txt)): na 2 052–2 056 bodech
(uvnitř oblasti, mimo ni, kolem optima, přesně v optimu, v minimech komponent a s nulovými souřadnicemi po
rotaci) je **maximální relativní odchylka od referenční třídy 4,6·10⁻¹⁶**, hodnota v `OptimumPosition` souhlasí
s `OptimumValue` a žádný bod není lepší než optimum.

Poznámka: README soutěže, odkud benchmark pochází, zakazuje benchmark upravovat. To se týká soutěže, ne tohoto
úkolu. Pro jistotu jsem proto **celý experiment provedl oběma způsoby**: s vektorizovanou funkcí i s původní
třídou `GNBG` bez jakékoli úpravy (běh trval 17,7 h); výsledky obou způsobů jsou porovnány v 3.5.

### 3.2 Počítání ohodnocení a zastavení (`Run`)
- Každé ohodnocení bodu se počítá; rozpočet je dodržen **přesně** (poslední dávka se oříznula, neohodnocené body
  dostanou +∞, takže je žádný algoritmus nepřijme).
- Chyba = max(f − optimum, 0). Jakmile nejlepší chyba klesne pod **10⁻⁸**, běh se zastaví a ohodnocení se
  započítají jen do prvního bodu, který práh splnil (`hit_fes`).
- Historie: nejlepší chyba po k · max_evals / 1000 ohodnoceních (k = 1…1000); po skončení běhu zůstává na poslední
  hodnotě. Průměrný průběh v grafech je aritmetický průměr těchto historií přes 31 běhů, takže osa x je
  skutečně počet ohodnocení a ne iterací.
- Seedy: běh `r` funkce `f` algoritmu `a` používá generátor `default_rng([42, f, r, a])`; počáteční populace
  (50 × D bodů) je pro daný běh stejná pro všechny algoritmy (každý použije prvních NP řádků).

### 3.3 Kontrola funkčnosti ([self_check.py](self_check.py))
Spouští se před každým experimentem (f11 jako jednokomponentová, f16 jako vícekomponentová funkce):

| Kontrola | Výsledek |
|----------|----------|
| rozpočet: dávka větší než zbývající FES se ořízne, neohodnocené body = +∞, po konci další FES nepřibývají | OK |
| práh: zastavení přesně na prvním bodu, který ho splní; `hit_fes` = počet FES; chyba < práh | OK |
| historie po dávkách = historie po jednom bodu | OK |
| **každý z 10 algoritmů:** funkce volána přesně `budget`-krát (rozpočet není násobkem velikosti dávky), **žádný ohodnocený bod mimo oblast**, historie nerostoucí, `best_x` skutečně dává `best_error` | OK |
| **každý z 10 algoritmů** se při velmi volném prahu zastaví hned při prvním zásahu a spotřebuje méně než rozpočet | OK |
| ověření optima: f(OptimumPosition) = OptimumValue | OK |

Navíc jsem jednorázově (skript není součástí odevzdání) ověřil, že algoritmy fungují, na GNBG instanci typu
sféra (D = 30, 200 000 FES, 5 běhů): DE/rand/1, jDE, PSO-1/2/3 a SOMA All-To-Best dosáhly prahu 10⁻⁸ (v mediánu),
SOMA All-To-Random a All-To-All nikoli (chyba 10⁻²–10⁻³; v Úkolu 5 byl All-To-Best také nejrychlejší na
unimodální funkci), GA skončil s chybou ≈ 1 a **DE/best/1/bin se s NP = 50 zasekl** (chyba ≈ 10³; s NP = 100
≈ 10², s NP = 300 mezi 7·10⁻³ a 8). To odpovídá předčasné konvergenci, ne chybě v kódu, ale nedokazuje to
samo o sobě, že chyba není — jen že ostatní algoritmy sdílející stejný kód konvergují.

### 3.4 Nezávislé ověření správnosti ([audit/](audit/))
Po dokončení experimentu jsem správnost ověřil ještě samostatnými skripty (výstupy `audit/*_output.txt`):

| Ověření | Výsledek |
|---------|----------|
| **audit_reference.py (a):** uložená nejlepší řešení všech 930 běhů přehodnocena **původní referenční třídou GNBG**; shoda chyby i rozhodnutí „práh splněn" | OK, max. absolutní odchylka 7,3·10⁻¹² |
| **audit_reference.py (b):** všech 10 algoritmů × f11, f13, f16 puštěno přímo nad referenční třídou (4 000 FES); její vlastní počítadlo `FE` a `BestFoundResult` | `FE` = 4 000 = moje FES, `BestFoundResult` = můj nejlepší výsledek; rozdíl proti rychlé verzi ≤ 6·10⁻¹⁵ (relativně) |
| **audit_regression.py:** PSO (3), DE (3) a SOMA (3) z této práce vs. kódy z Úkolů 4, 3, 5 na Sphere, Rastrigin a Rosenbrock (D = 10) se stejnými daty a seedy | **bitově shodné nejlepší hodnoty ve všech 27 případech** (to dokládá, že algoritmy dělají totéž co ve validovaných úkolech) |
| **audit_regression.py (GA):** GA z Úkolu 2 má jiné pořadí náhodných čísel (křížení po dvojicích ve smyčce), srovnání jen statistické: Sphere D = 10, 10 000 FES, 30 běhů | medián 5,6·10⁻⁴ (Úkol 2) vs. 4,8·10⁻⁴ (zde) — stejný řád |
| **audit_results.py:** všech 930 souborů; FES = rozpočet, nebo = `hit_fes` při úspěchu; chyba < 10⁻⁸ ⇔ úspěch; historie nerostoucí; `best_x` v mezích; **přepočet všech statistik** nezávisle na `analyze.py` a shoda s tabulkou v README | 0 problémů, 0 nesrovnalostí |
| **audit_reproducibility.py:** 30 běhů (f11, f13, f16 × 10 algoritmů) přepočteno od nuly | **30/30 bit po bitu shodných** s uloženými |

| **audit_compare_reference.py:** celý experiment s původní třídou GNBG vs. vektorizovaná verze, všech 930 běhů | viz 3.5 |

`audit_regression.py` vyžaduje, aby složky Úkolů 2–5 ležely vedle `Ukol6`; `audit_reference.py` potřebuje scipy a stažený
referenční repozitář (cesta jako argument).

### 3.5 Experiment proveden oběma způsoby: původní třída GNBG vs. vektorizovaná verze
Celý experiment (3 funkce × 10 algoritmů × 31 běhů = 930 běhů) jsem provedl **dvakrát se stejnými semínky,
stejnými počátečními populacemi, stejnými algoritmy a parametry**; lišil se jen výpočet hodnoty funkce:

- **vektorizovaná verze** (`results/`, 11,4 min na 8 procesech),
- **původní třída `GNBG`** z referenčního repozitáře, doslovně zkopírovaná do [reference_gnbg.py](reference_gnbg.py),
  která ohodnocuje body po jednom (`results_reference/`, **17,7 h** na 8 procesech, tj. asi 93× déle; jeden běh
  na f16 trval ≈ 19 min). Parametry instancí se berou z `instances/*.npz`, tj. z týchž `.mat` souborů.

U původní třídy každý běh navíc hlídá, že jeho FES, nejlepší hodnota a počet FES při prvním dosažení prahu
souhlasí s **vlastní evidencí původní třídy** (`FE`, `BestFoundResult`, `AcceptanceReachPoint`); při neshodě by běh
skončil chybou. Všech 930 běhů doběhlo bez chyby, tedy kontrola prošla (log: `experiment_log_reference.txt`).

Porovnání ([audit/audit_compare_reference.py](audit/audit_compare_reference.py), výstup
[audit/audit_compare_reference_output.txt](audit/audit_compare_reference_output.txt)):

| Měřítko | Výsledek |
|---------|----------|
| běhy se shodnou finální chybou (relativně 10⁻⁶), spotřebou FES i FES do prahu | **899 z 930** |
| odlišné běhy | 31: PSO-1 na f11 (13), PSO-3 na f11 (9), PSO-1 na f16 (5), PSO-3 na f13 (3), PSO-2 na f11 (1) |
| dvojice (funkce, algoritmus) bez jediného odlišného běhu | 25 z 30: **GA, všechny tři DE a všechny tři SOMA na všech funkcích** a dále PSO-1 a PSO-2 na f13, PSO-2 a PSO-3 na f16 (shoda ve všech 31 bězích) |
| počet běhů, které dosáhly prahu 10⁻⁸ | **shodný u všech 30 dvojic** |
| pořadí algoritmů podle průměru | **beze změny na f11, f13 i f16** |
| největší rozdíl v buňce tabulky (průměr, std, medián, min, max) | f16 PSO-1, minimum: 8,9·10⁻⁹ vs. 7,4·10⁻⁹ (obě pod prahem); f11 PSO-1, medián: 57,9 vs. 71,3; všechny ostatní buňky se liší o méně než 2,1 % |

Porovnání některých buněk (průměr / medián, původní třída vs. vektorizovaná): f11 PSO-1 100,2 / 57,9 vs.
101,4 / 71,3; f11 PSO-3 27,27 / 0,624 vs. 27,17 / 0,631; f13 PSO-3 1117,1 / 1093,3 vs. 1115,7 / 1093,3.
Celé statistiky původního běhu jsou v [statistics_reference.csv](statistics_reference.csv), buňka po buňce v
[comparison_reference_vs_vectorized.csv](comparison_reference_vs_vectorized.csv).

**Výklad.** Hodnoty obou funkcí se liší jen v nejnižších číslicích (v 3.4: odchylka ≤ 7,3·10⁻¹²), pravděpodobně
zaokrouhlením při jiném pořadí operací. PSO je na takové drobné rozdíly citlivé: porovnání se rozhodne jinak,
trajektorie se od určitého místa rozejde a běh dopadne jinak. V 31 odlišných bězích je začátek průběhu shodný;
první rozdíl se objeví nejdřív po ≈ 4 % rozpočtu, v mediánu po ≈ 54 %. Podobně se u 17 běhů DE/best/1/bin liší
průběh v některém kontrolním bodě (relativně o více než 10⁻⁹), ale finální výsledek vychází stejně. Je to
nejpravděpodobnější vysvětlení, nikoli dokázané. Důležité je, že
rozdíly nejsou systematické: nemění úspěšnost, pořadí ani závěry v kapitole 7. Statistické tabulky v kapitolách
5–6 pocházejí z vektorizované verze; původní třída dává stejné závěry (jednotlivá čísla v řádcích PSO-1/PSO-3 se
mohou lišit, viz výše).

## 4. Spuštění
```bash
../.venv/bin/python run_experiment.py     # 930 běhů, ~11 min na 8 jádrech; přerušitelné (hotové běhy se přeskočí)
../.venv/bin/python analyze.py            # tabulky a grafy z uložených výsledků
../.venv/bin/python run_experiment.py --reference   # totéž s původní třídou GNBG (~17,7 h na 8 jádrech), do results_reference/
../.venv/bin/python audit/audit_compare_reference.py  # porovnání obou způsobů
```
Experiment je přerušitelný: výsledek každého běhu se ukládá hned (`results/…/run_XX.npz`) a při dalším spuštění
se hotové běhy přeskočí. Měřený čas celého experimentu: **11,4 min** (8 procesů; součet času běhů ≈ 1,5 h).
Potřeba: Python 3 + numpy + matplotlib (scipy jen pro `convert_instances.py` a `verify_gnbg.py`).

## 5. Výsledky
### 5.1 Statistika finální chyby (f − optimum), 31 běhů
Std.Dev. je výběrová směrodatná odchylka (n − 1). Nula v tabulce znamená chybu přesně 0 (v rámci
zaokrouhlení). Soubory: [statistics.csv](statistics.csv), [statistics.md](statistics.md).

| Funkce | Algoritmus | Průměr | Std.Dev. | Medián | Min. | Max. |
|---|---|---|---|---|---|---|
| f11 | GA (real, Gauss) | 8.940e+03 | 6.093e+03 | 1.022e+04 | 1.166e+02 | 2.039e+04 |
| f11 | DE/rand/1/bin | 8.983e-09 | 7.776e-10 | 9.297e-09 | 7.034e-09 | 9.972e-09 |
| f11 | DE/best/1/bin | 5.988e+03 | 3.469e+03 | 5.688e+03 | 1.125e+03 | 1.832e+04 |
| f11 | jDE | 8.894e-09 | 8.412e-10 | 9.126e-09 | 6.701e-09 | 9.990e-09 |
| f11 | PSO-1 | 1.014e+02 | 1.256e+02 | 7.125e+01 | 7.028e+00 | 6.329e+02 |
| f11 | PSO-2 | 7.437e+03 | 5.546e+03 | 6.597e+03 | 5.050e+02 | 2.001e+04 |
| f11 | PSO-3 | 2.717e+01 | 1.237e+02 | 6.311e-01 | 4.214e-05 | 6.914e+02 |
| f11 | SOMA All-To-Best | 7.834e+02 | 1.095e+03 | 4.130e+02 | 1.375e+01 | 5.284e+03 |
| f11 | SOMA All-To-Random | 2.094e+02 | 1.603e+02 | 1.855e+02 | 2.500e+00 | 5.859e+02 |
| f11 | SOMA All-To-All | 6.118e+02 | 6.882e+02 | 3.164e+02 | 6.539e+01 | 3.281e+03 |
| f13 | GA (real, Gauss) | 1.837e+03 | 6.459e+02 | 1.807e+03 | 7.544e+02 | 3.147e+03 |
| f13 | DE/rand/1/bin | 1.254e+04 | 2.808e+03 | 1.223e+04 | 7.434e+03 | 1.778e+04 |
| f13 | DE/best/1/bin | 1.314e+04 | 7.623e+03 | 1.217e+04 | 2.280e+03 | 3.165e+04 |
| f13 | jDE | 1.656e+03 | 6.054e+02 | 1.619e+03 | 4.253e+02 | 2.726e+03 |
| f13 | PSO-1 | 4.721e+03 | 3.657e+03 | 3.132e+03 | 1.435e+03 | 1.626e+04 |
| f13 | PSO-2 | 1.558e+03 | 4.086e+02 | 1.479e+03 | 9.001e+02 | 2.574e+03 |
| f13 | PSO-3 | 1.116e+03 | 2.654e+02 | 1.093e+03 | 6.666e+02 | 1.797e+03 |
| f13 | SOMA All-To-Best | 8.399e+03 | 3.454e+03 | 7.797e+03 | 2.111e+03 | 1.543e+04 |
| f13 | SOMA All-To-Random | 1.368e+04 | 3.530e+03 | 1.407e+04 | 5.462e+03 | 2.044e+04 |
| f13 | SOMA All-To-All | 1.440e+04 | 4.171e+03 | 1.333e+04 | 7.743e+03 | 2.306e+04 |
| f16 | GA (real, Gauss) | 5.120e+02 | 2.609e+02 | 6.002e+02 | 1.984e-02 | 6.822e+02 |
| f16 | DE/rand/1/bin | 6.686e+02 | 3.717e+01 | 6.821e+02 | 5.296e+02 | 6.821e+02 |
| f16 | DE/best/1/bin | 2.136e+03 | 1.122e+03 | 1.856e+03 | 3.156e+02 | 5.028e+03 |
| f16 | jDE | 6.653e+02 | 4.032e+01 | 6.821e+02 | 5.296e+02 | 6.821e+02 |
| f16 | PSO-1 | 5.342e+02 | 2.438e+02 | 6.001e+02 | 7.362e-09 | 6.821e+02 |
| f16 | PSO-2 | 5.809e+02 | 2.005e+02 | 6.821e+02 | 9.268e-09 | 6.821e+02 |
| f16 | PSO-3 | 5.073e+02 | 2.583e+02 | 6.001e+02 | 7.480e-09 | 6.821e+02 |
| f16 | SOMA All-To-Best | 5.148e+02 | 2.600e+02 | 6.001e+02 | 9.589e-09 | 6.821e+02 |
| f16 | SOMA All-To-Random | 3.820e+02 | 2.871e+02 | 5.297e+02 | 9.957e-09 | 6.821e+02 |
| f16 | SOMA All-To-All | 3.978e+02 | 2.774e+02 | 5.296e+02 | 9.999e-09 | 6.821e+02 |

### 5.2 Dosažení prahu 10⁻⁸ a spotřeba ohodnocení
Počet z 31 běhů, které dosáhly chyby < 10⁻⁸, a průměrný počet FES do jejího dosažení (jen z úspěšných běhů).
Soubor: [statistics_extended.csv](statistics_extended.csv) (obsahuje i průměrný čas běhu); jednotlivé běhy:
[raw_results.csv](raw_results.csv).

| Funkce | Algoritmus | Běhů s chybou < 10⁻⁸ | Průměrné FES do prahu | Průměrná spotřeba FES |
|---|---|---|---|---|
| f11 | GA (real, Gauss) | 0/31 | – | 500 000 |
| f11 | DE/rand/1/bin | 31/31 | 85 642 | 85 642 |
| f11 | DE/best/1/bin | 0/31 | – | 500 000 |
| f11 | jDE | 31/31 | 64 839 | 64 839 |
| f11 | PSO-1 | 0/31 | – | 500 000 |
| f11 | PSO-2 | 0/31 | – | 500 000 |
| f11 | PSO-3 | 0/31 | – | 500 000 |
| f11 | SOMA All-To-Best | 0/31 | – | 500 000 |
| f11 | SOMA All-To-Random | 0/31 | – | 500 000 |
| f11 | SOMA All-To-All | 0/31 | – | 500 000 |
| f13 | GA (real, Gauss) | 0/31 | – | 500 000 |
| f13 | DE/rand/1/bin | 0/31 | – | 500 000 |
| f13 | DE/best/1/bin | 0/31 | – | 500 000 |
| f13 | jDE | 0/31 | – | 500 000 |
| f13 | PSO-1 | 0/31 | – | 500 000 |
| f13 | PSO-2 | 0/31 | – | 500 000 |
| f13 | PSO-3 | 0/31 | – | 500 000 |
| f13 | SOMA All-To-Best | 0/31 | – | 500 000 |
| f13 | SOMA All-To-Random | 0/31 | – | 500 000 |
| f13 | SOMA All-To-All | 0/31 | – | 500 000 |
| f16 | GA (real, Gauss) | 0/31 | – | 1 000 000 |
| f16 | DE/rand/1/bin | 0/31 | – | 1 000 000 |
| f16 | DE/best/1/bin | 0/31 | – | 1 000 000 |
| f16 | jDE | 0/31 | – | 1 000 000 |
| f16 | PSO-1 | 5/31 | 327 456 | 891 525 |
| f16 | PSO-2 | 3/31 | 23 867 | 905 536 |
| f16 | PSO-3 | 6/31 | 42 686 | 814 713 |
| f16 | SOMA All-To-Best | 6/31 | 265 476 | 857 834 |
| f16 | SOMA All-To-Random | 1/31 | 640 024 | 988 388 |
| f16 | SOMA All-To-All | 1/31 | 907 074 | 997 002 |

### 5.3 Pořadí podle průměru
Pořadí algoritmů (1 = nejnižší průměrná chyba) na každé funkci a průměr pořadí:

| Algoritmus | f11 | f13 | f16 | Průměr pořadí |
|---|---|---|---|---|
| PSO-3 | 3 | 1 | 3 | 2,33 |
| jDE | 1 | 3 | 8 | 4,00 |
| PSO-1 | 4 | 5 | 6 | 5,00 |
| SOMA All-To-Random | 5 | 9 | 1 | 5,00 |
| DE/rand/1/bin | 2 | 7 | 9 | 6,00 |
| GA (real, Gauss) | 10 | 4 | 4 | 6,00 |
| PSO-2 | 9 | 2 | 7 | 6,00 |
| SOMA All-To-All | 6 | 10 | 2 | 6,00 |
| SOMA All-To-Best | 7 | 6 | 5 | 6,00 |
| DE/best/1/bin | 8 | 8 | 10 | 8,67 |

## 6. Grafy průměrného průběhu
Osa x = počet ohodnocení účelové funkce, osa y = průměrná nejlepší chyba z 31 běhů (logaritmická; průměr pod
10⁻¹² by se zobrazil na 10⁻¹²). Běhy, které dosáhly prahu, zůstávají na dosažené hodnotě (< 10⁻⁸).

![f11](convergence_f11.png)
![f13](convergence_f13.png)
![f16](convergence_f16.png)

## 7. Vyhodnocení

**f11 (1 komponenta, 500 000 FES).** Jedinou skupinou, která dosáhla prahu, jsou **DE/rand/1/bin a jDE (31/31
běhů)**, průměrně po 85 642, resp. 64 839 ohodnoceních (jDE je o ~24 % rychlejší). Žádný z ostatních osmi
algoritmů prahu nedosáhl. Z nich vychází nejlépe PSO-3 (medián 0,63; minimum 4,2·10⁻⁵, ale průměr 27 kvůli
několika horším běhům) a PSO-1 (průměr 101); SOMA je řádově horší (průměr 209–783), a GA, DE/best/1/bin a PSO-2
se zasekly na chybě 10³–10⁴ (v grafu jsou to vodorovné čáry už brzy na začátku běhu).

**f13 (1 komponenta, 500 000 FES).** Žádný algoritmus se k optimu nepřiblížil (nejlepší průměrná chyba 1,1·10³).
Nejlépe vychází **PSO-3 (průměr 1,1·10³)**, dále PSO-2 (1,6·10³), jDE (1,7·10³) a GA (1,8·10³); nejhorší jsou
DE/rand/1/bin, DE/best/1/bin a obě SOMA strategie All-To-Random a All-To-All (1,3–1,4·10⁴). Zajímavé je, že
**DE/rand/1/bin, druhá nejlepší na f11, je na f13 v nejhorší skupině** (průměr 1,3·10⁴, 7. místo z 10): pořadí
algoritmů se mezi funkcemi silně mění. Samotnou povahu instancí jsem nezkoumal (viz popis v arXiv:2312.07034), takže příčinu nedokážu
z těchto dat určit.

**f16 (5 komponent, 1 000 000 FES).** Chyby se u většiny běhů dělí do diskrétních hladin: rozdíly mezi minimem
každé komponenty a globálním optimem jsou 529,6; 600,1; 682,1 a 580,1 (globální komponenta má 0). U **7 z 10 algoritmů**
(GA, DE/rand/1/bin, jDE, PSO-1/2/3, SOMA All-To-Best) končí **všech 31 běhů** do 0,5 od některé z těchto hladin, tj. běh
buď najde globální komponentu (chyba < 10⁻⁸), nebo uvízne v minimu jiné komponenty. Výjimky: u **DE/best/1/bin** neleží na
hladině žádný běh (chyby 316–5 000, zasekne se mimo minima komponent) a u **SOMA All-To-Random a All-To-All** je na hladině
jen 19/31, resp. 17/31 běhů; ostatní mají chyby od 0,6 do ≈ 365, tedy pravděpodobně nedokonvergovaly (jejich křivky na
konci ještě klesají). Celkem leží 253 z 310 běhů na hladině. Prahu dosáhlo jen **22 z 310 běhů**: PSO-3 6/31, SOMA All-To-Best 6/31, PSO-1 5/31, PSO-2
3/31, SOMA All-To-Random a All-To-All po 1/31; GA, DE (všechny tři varianty) 0/31. O průměru tak rozhoduje
hlavně podíl běhů, které trefí správnou komponentu. Nejnižší průměr má **SOMA All-To-Random (382)** a All-To-All
(398) — pomalu, ale vytrvale klesají a od zhruba 500 000 FES jsou v grafu pod ostatními algoritmy (příčinu jsem
nezkoumal). DE/best/1/bin je s průměrem 2 136 nejhorší (zasekne se hned na začátku).

**Celkově.** Nejlepší průměrné pořadí má **PSO-3 (2,33)**, následuje jDE (4,00); DE/best/1/bin je nejhorší (8,67).
Žádný algoritmus ale není nejlepší všude: jDE je první na f11 a osmý na f16, SOMA All-To-Random je první na f16 a
devátá na f13. Variantu s lokálním sousedstvím (PSO-3, kruh) a adaptivní jDE považuji na základě těchto dat za
nejrobustnější; pořadí mezi algoritmy s blízkým průměrem (např. PSO-1, SOMA All-To-Random, GA, SOMA All-To-Best
s průměrem pořadí 5–6) je ale v rámci rozptylu, který je v tabulce velký (směrodatná odchylka často srovnatelná
s průměrem). **Statistické testy jsem nepočítal** (zadání je nevyžadovalo), takže o rozdílech mezi blízkými
algoritmy nelze tvrdit, že jsou průkazné.

## 8. Omezení
- **Parametry nebyly pro D = 30 laděny** — jsou převzaté z úkolů pro D = 10 (NP = 50 apod.). NP = 50 je pro D = 30
  málo zejména pro DE/best/1/bin, která se zasekává (viz 3.3 a výsledky); jiné nastavení by pořadí mohlo změnit.
- **GA** má σ mutace = 5 % šířky oblasti (= 10 jednotek) a nesnižuje ji, takže jemné doladění bez dalších
  mechanismů nezvládá; to platí pro jeho výsledky na f11 (zaseknutí).
- Pořadí algoritmů je odvozeno z jednoho nastavení a jen ze **tří** funkcí; z toho nelze zobecňovat na celý benchmark.
- Tabulky a grafy v kapitolách 5–6 jsou z vektorizovaného GNBG (mé provedení, ověřené v 3.1); experiment jsem
  provedl i s původní třídou GNBG (3.5): 899 z 930 běhů vyšlo shodně, ostatních 31 (PSO) se liší, ale úspěšnost
  i pořadí jsou stejné.
- Příčiny chování na jednotlivých funkcích (např. proč selhává DE/rand/1/bin na f13) jsem nezkoumal.
