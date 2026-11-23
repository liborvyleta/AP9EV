# Úkol 5 — SOMA: All-To-Best, All-To-Random, All-To-All

## 1. Zadání
Implementovat algoritmus SOMA (Self-Organizing Migrating Algorithm) ve třech verzích
(strategiích) a otestovat je na testovacích funkcích (minimalizace); postup podle přednášky
a schématu SOMA. Ukončovací podmínkou je, stejně jako v předchozích úkolech, počet
ohodnocení MAXFES.

| Strategie     | Leader                                   | Kdo migruje                | Kdy se pozice uplatní            |
|---------------|------------------------------------------|----------------------------|----------------------------------|
| All-To-Best   | nejlepší jedinec na začátku kola         | všichni ostatní k leaderovi | ihned po migraci jedince         |
| All-To-Random | náhodný jedinec vybraný na začátku kola  | všichni ostatní k leaderovi | ihned po migraci jedince         |
| All-To-All    | každý ostatní jedinec                    | každý ke všem ostatním      | až po migraci všech jedinců      |

(All-To-Best je strategie „All-To-One" ze slidů s leaderem = nejlepším jedincem.)

## 2. Teorie

### 2.1 Princip SOMA
SOMA je populační algoritmus inspirovaný sociální spoluprací: jedinci se nepohybují po
malých krocích jako v PSO, ale „skáčou" po přímce směrem k leaderovi, a to **dál než až k němu**
(PathLength > 1). Stochastická složka (perturbace) se zavádí diskrétním vektorem PRTVector,
který funguje podobně jako mutace — jedinec se na cestě k leaderovi pohybuje jen v části
dimenzí. Jedna iterace se jmenuje **migrační kolo**.

Pohyb jedince i k leaderovi L (po složkách j):

```
x_ij(t) = x_ij,start + (x_Lj − x_ij,start) · t · PRTVector_j,    t = Step, 2·Step, …, PathLength
PRTVector_j = 1, pokud rand_j < PRT, jinak 0
```

Jedinec je ohodnocen na každém bodě cesty a po migraci se přesune na **nejlepší bod cesty
včetně startovní pozice**, takže se nikdy nezhorší (ve schématu: nová pozice 186,89 po cestě
z 261,36).

### 2.2 Strategie
- **All-To-Best:** leader = nejlepší jedinec na začátku kola; zbylých NP − 1 jedinců migruje
  k němu. Nejrychlejší konvergence, nejmenší diverzita.
- **All-To-Random:** leader se na začátku kola vybere náhodně (rovnoměrně ze všech jedinců);
  ostatní k němu migrují. Směr pohybu nezávisí na kvalitě leadera, proto je prohledávání
  explorativnější.
- **All-To-All:** každý jedinec migruje ke všem NP − 1 ostatním, vždy ze své **startovní**
  pozice (po každé migraci se „vrací"); novou pozici (nejlepší bod ze všech cest) přebírají
  všichni jedinci až po dokončení kola. Nejdražší, ale nejrobustnější vůči leaderovi.

### 2.3 Parametry a rozpočet
| Parametr   | Význam                                   | Hodnota v experimentu |
|------------|------------------------------------------|-----------------------|
| PathLength | jak daleko za startem cesta vede (1 = leader) | 3 (doporučeno 2–3) |
| Step       | krok t                                   | 0,11 (doporučeno 0,11; 0,22; …) |
| PRT        | pravděpodobnost, že se dimenze zapojí    | 0,3 (doporučeno)      |
| NP         | velikost populace                        | 25 (ATB, ATR), 10 (ATA) |

Slidy upozorňují, že Step nemá být „kulatý" (0,1; 0,25; 0,5), aby jedinec nestál přesně na
leaderovi (t = 1) — u 0,11 k tomu nedojde (1/0,11 není celé číslo).

Počet ohodnocení jednoho kola (CFE ze slidů, kde Migrations = 1):

```
All-To-Best, All-To-Random:  (NP − 1) · PathLength / Step                   = (NP − 1) · 27
All-To-All:                  NP · (NP − 1) · PathLength / Step              = NP · (NP − 1) · 27
```

Při MAXFES = 100 000 to dává pro NP = 25 přibližně 154 kol u ATB/ATR (648 FES na kolo),
ale jen 41 kol u ATA s NP = 10 (2 430 FES na kolo); ATA s NP = 25 by měl kolo za 16 200 FES.
Proto slidy doporučují pro ATA menší populaci a proto má ATA v experimentu NP = 10.

## 3. Implementace ([soma.py](soma.py))
Python + NumPy; migrace jedince (resp. všechny migrace jedince v ATA) se ohodnocují jedním
voláním účelové funkce.

- `run_soma(func, low, high, strategy, init_pos, rng, …)` – jádro pro všechny tři strategie.
- `path_steps`, `make_prt_vector`, `migration_path` – kroky t, PRTVector a body cesty podle
  vzorce výše (`migration_path` je vektorizovaná i přes všechny leadery najednou pro ATA).
- `_Tracker` – počítá ohodnocení a hlídá rozpočet: poslední migrace se ořízne, takže funkce
  je volána **přesně MAXFES-krát**; eviduje nejlepší nalezený bod a historii (FES, best).
- `self_check()` – kontroly z 4.1, spouští se vždy před experimentem.

Spuštění (z adresáře `Ukol5`, trvá ~20 s):
```bash
../.venv/bin/python soma.py
```
Vytvoří `statistics.csv`, `significance.csv`, `convergence.png`, `final_boxplot.png`.

Doplňková analýza [analysis.py](analysis.py) (importuje `soma.py`, trvá ~4 min) měří diverzitu
roje v čase a citlivost na NP (10, 25, 50, 100) a PRT (0,1 – 0,9); vytvoří `diversity.png`,
`np_sweep.csv/png`, `prt_sweep.csv/png`:
```bash
../.venv/bin/python analysis.py
```

### 3.1 Rozhodnutí tam, kde slidy nic neříkají
| Bod | Řešení | Důvod |
|-----|--------|-------|
| t = 0 | cesta začíná v t = Step; start se znovu neohodnocuje (ve schématu je t = 0 ve sloupci, ale má stejnou cenu jako jedinec) | start je už ohodnocen; sedí to na CFE ze slidů (PathLength / Step bodů na cestu) |
| PRTVector | jeden vektor na celou cestu (jako v schématu), aspoň jedna složka je vždy 1 | s PRTVector = (0, …, 0) by se jedinec nehýbal a celá cesta by plýtvala FES |
| Meze oblasti | složka bodu cesty mimo oblast se přegeneruje rovnoměrně v oblasti | ohodnocují se jen přípustné body (v testu ověřeno); mimo oblast vychází jen 0,1 – 1,4 % složek |
| Leader v ATB/ATR | vybírá se na začátku kola a v kole se nemění; sám leader nemigruje | podle slidů; odpovídá CFE s (NP − 1) |
| Zlepšení | jedinec se přesune jen při striktním zlepšení (`<`) | ve slidech `≤`, na výsledky nemá vliv |
| MinDiv | nepoužívá se; ukončuje jen MAXFES | aby všechny strategie vyčerpaly stejný rozpočet |

## 4. Experiment
- Funkce (D = 10, všechny mají minimum 0): **Sphere** [−5,12; 5,12] (unimodální),
  **Rosenbrock** [−5; 10] (úzké zakřivené údolí), **Rastrigin** [−5,12; 5,12] (mnoho
  pravidelných lokálních minim), **Schwefel** [−500; 500] (lokální minima daleko od
  globálního).
- MAXFES = 100 000 (= 10 000 · D), 30 nezávislých běhů, seed 42.
- Strategie se stejným NP (ATB a ATR) startují z **téže počáteční populace**; ATA bere
  prvních 10 jedinců z téže 25členné populace.
- „Cíl" = f ≤ 10⁻⁸; „FES do cíle" je průměr přes běhy, které cíl splnily.
- Statistické srovnání: Mannův–Whitneyův U test (oboustranný, normální aproximace s opravou na
  shody) na finálních hodnotách f z 30 běhů, **Holmova korekce** přes všech 12 testů, α = 0,05.

### 4.1 Kontrola funkčnosti
`self_check()` ověřuje:

| Kontrola                                                                                           | Výsledek |
|----------------------------------------------------------------------------------------------------|----------|
| **Příklad ze schématu SOMA** (f = Σ\|x\|, D = 6, Step 0,3, PathLength 3, Individual 2 → Leader 5, PRTVector (1, 0, 0, 1, 0, 1)): body cesty pro t = 0,3; 0,6; 3,0 a jejich ceny (261,3632 / 221,28934 / 186,89373 / 464,32608) souhlasí se schématem, minimum cesty 186,89373 je v t = 0,6 | OK |
| PRTVector: každý vektor má aspoň jednu jedničku, průměrný podíl jedniček ≈ PRT; PathLength 3 / Step 0,11 = 27 bodů | OK |
| funkce je volána přesně MAXFES-krát (rozpočet záměrně není násobkem kola → poslední migrace se ořízne) | OK, všechny 3 strategie |
| **žádný ohodnocený bod neleží mimo prohledávanou oblast**                                          | OK       |
| nejlepší nalezená fitness nikdy nezhorší a odpovídá nejlepšímu skutečně ohodnocenému bodu          | OK       |
| **CFE:** rozpočet NP + 3 · (cena kola) vyjde přesně na 3 dokončená kola, cena kola = (NP − 1) · 27 (ATB, ATR), NP · (NP − 1) · 27 (ATA) | OK |

Navíc `main()` po experimentu ověří, že všech 360 běhů spotřebovalo přesně MAXFES ohodnocení.

### 4.2 Výsledky (finální nejlepší fitness po 100 000 FES, 30 běhů)

| Funkce     | Strategie     | NP | best     | median   | mean     | std      | cíl 10⁻⁸ | FES do cíle | kol  |
|------------|---------------|----|----------|----------|----------|----------|----------|-------------|------|
| Sphere     | All-To-Best   | 25 | 7,3e-31  | 8,3e-29  | 2,0e-26  | 1,1e-25  | 30/30    | 31 931      | 154  |
| Sphere     | All-To-Random | 25 | 1,7e-16  | 9,9e-15  | 1,2e-13  | 2,4e-13  | 30/30    | 60 396      | 154  |
| Sphere     | All-To-All    | 10 | 1,8e-13  | 5,9e-12  | 3,9e-11  | 1,0e-10  | 30/30    | 75 664      | 41   |
| Rosenbrock | All-To-Best   | 25 | 1,1e-3   | 1,56     | 4,92     | 14,2     | 0/30     | –           | 154  |
| Rosenbrock | All-To-Random | 25 | 0,108    | 1,73     | 5,36     | 15,5     | 0/30     | –           | 154  |
| Rosenbrock | All-To-All    | 10 | 0,022    | 1,06     | 1,38     | 1,40     | 0/30     | –           | 41   |
| Rastrigin  | All-To-Best   | 25 | 0        | 0,995    | 1,46     | 1,30     | 6/30     | 42 420      | 154  |
| Rastrigin  | All-To-Random | 25 | 0        | 7,6e-11  | 0,564    | 0,664    | 16/30    | 73 586      | 154  |
| Rastrigin  | All-To-All    | 10 | 6,5e-11  | 5,9e-9   | 0,365    | 0,544    | 17/30    | 93 336      | 41   |
| Schwefel   | All-To-Best   | 25 | 0        | 0        | 75,0     | 94,2     | 17/30    | 43 925      | 154  |
| Schwefel   | All-To-Random | 25 | 0        | 4,1e-12  | 7,90     | 29,5     | 28/30    | 77 596      | 154  |
| Schwefel   | All-To-All    | 10 | 2,4e-9   | 1,5e-8   | 23,7     | 47,4     | 12/30    | 97 291      | 41   |

„kol" = průměrný počet dokončených migračních kol. Úplná data (včetně `worst` a podílu
přegenerovaných složek) jsou v [statistics.csv](statistics.csv).

### 4.3 Statistické srovnání (Mann–Whitney, finální fitness)
P-hodnoty po Holmově korekci (tučně p < 0,05); v závorce strategie s nižším mediánem.

| Funkce     | ATB vs ATR     | ATB vs ATA     | ATR vs ATA     |
|------------|----------------|----------------|----------------|
| Sphere     | **3,6e-10** (ATB) | **3,6e-10** (ATB) | **7,4e-10** (ATR) |
| Rosenbrock | 0,93 (ATB)     | 0,93 (ATA)     | 0,29 (ATA)     |
| Rastrigin  | 0,93 (ATR)     | 0,29 (ATA)     | 0,29 (ATR)     |
| Schwefel   | 0,93 (ATB)     | 0,64 (ATB)     | **2,6e-8** (ATR) |

Bez korekce by vyšly „průkazné" ještě tři dvojice (Rosenbrock ATR vs ATA p = 0,047; Rastrigin
ATB vs ATA p = 0,037 a ATR vs ATA p = 0,038), po Holmově korekci na 12 testů už ne — ty rozdíly
proto nelze brát jako prokázané. Nekorigované hodnoty jsou v [significance.csv](significance.csv)
(sloupce `p_value` a `p_holm`).

### 4.4 Grafy
Medián a mezikvartilové pásmo nejlepší fitness přes FES (logaritmická osa; u Rastriginu a
Schweflu se hodnoty pod 10⁻¹² zobrazují na 10⁻¹², protože běhy často dojdou na přesnou 0):

![Konvergence](convergence.png)

Rozdělení finálních hodnot z 30 běhů (jednotlivé běhy jako body; Sphere a Rosenbrock
logaritmicky, Rastrigin a Schwefel lineárně):

![Finální řešení](final_boxplot.png)

### 4.5 Diverzita roje
Diverzita = průměrná vzdálenost jedinců od těžiště roje vydělená úhlopříčkou oblasti
(0 = všichni v jednom bodě), měřená po každém migračním kole. Medián z 30 běhů:

| Funkce     | Strategie     | 20 000 FES | 100 000 FES |
|------------|---------------|------------|-------------|
| Rosenbrock | All-To-Best   | 0,017      | 0,0023      |
| Rosenbrock | All-To-Random | 0,028      | 0,0013      |
| Rosenbrock | All-To-All    | 0,046      | 0,0045      |
| Rastrigin  | All-To-Best   | 0,0025     | 2,1e-10     |
| Rastrigin  | All-To-Random | 0,026      | 4,1e-9      |
| Rastrigin  | All-To-All    | 0,052      | 1,5e-7      |
| Schwefel   | All-To-Best   | 6,5e-4     | 5,0e-10     |
| Schwefel   | All-To-Random | 0,032      | 2,3e-9      |
| Schwefel   | All-To-All    | 0,11       | 1,0e-7      |

(Sphere: všechny strategie klesají exponenciálně, ATB nejrychleji — 5e-16 po 100 000 FES.)

![Diverzita roje](diversity.png)

### 4.6 Citlivost na velikost populace NP
Medián finální fitness (v závorce počet běhů z 30, které dosáhly cíle 10⁻⁸); ostatní
parametry jako v hlavním experimentu, MAXFES stále 100 000. Sloupce NP = 25 (ATB, ATR) a
NP = 10 (ATA) přesně odpovídají hlavní tabulce.

| Funkce     | Strategie     | NP = 10          | NP = 25          | NP = 50          | NP = 100         |
|------------|---------------|------------------|------------------|------------------|------------------|
| Sphere     | All-To-Best   | 1,8e-53 (30)     | 8,3e-29 (30)     | 1,6e-16 (30)     | 2,8e-9 (24)      |
| Sphere     | All-To-Random | 3,8e-35 (30)     | 9,9e-15 (30)     | 1,4e-7 (7)       | 5,0e-4 (0)       |
| Sphere     | All-To-All    | 5,9e-12 (30)     | 0,055 (0)        | 3,2 (0)          | 10,0 (0)         |
| Rosenbrock | All-To-Best   | 1,71 (0)         | 1,56 (0)         | 1,04 (0)         | 2,86 (0)         |
| Rosenbrock | All-To-Random | 1,30 (0)         | 1,73 (0)         | 3,11 (0)         | 14,3 (0)         |
| Rosenbrock | All-To-All    | 1,06 (0)         | 55,7 (0)         | 1 870 (0)        | 8 810 (0)        |
| Rastrigin  | All-To-Best   | 2,49 (2)         | 0,995 (6)        | 1,3e-12 (16)     | 4,0e-6 (0)       |
| Rastrigin  | All-To-Random | 1,49 (8)         | 7,6e-11 (16)     | 1,7e-5 (0)       | 0,24 (0)         |
| Rastrigin  | All-To-All    | 5,9e-9 (17)      | 4,54 (0)         | 37,0 (0)         | 62,8 (0)         |
| Schwefel   | All-To-Best   | 237 (6)          | 0 (17)           | 9,1e-13 (24)     | 1,4e-5 (0)       |
| Schwefel   | All-To-Random | 0 (19)           | 4,1e-12 (28)     | 3,4e-4 (0)       | 0,64 (0)         |
| Schwefel   | All-To-All    | 1,5e-8 (12)      | 46,1 (0)         | 1 230 (0)        | 1 850 (0)        |

![Citlivost na NP](np_sweep.png)
(medián pod 10⁻¹² je v grafu zobrazen na 10⁻¹²)

### 4.7 Citlivost na PRT
Medián finální fitness (v závorce počet běhů z 30 s dosaženým cílem), hlavní NP; PRT = 0,3
odpovídá hlavní tabulce.

| Funkce     | Strategie     | PRT 0,1       | PRT 0,3       | PRT 0,5       | PRT 0,7       | PRT 0,9       |
|------------|---------------|---------------|---------------|---------------|---------------|---------------|
| Sphere     | All-To-Best   | 1,5e-28 (30)  | 8,3e-29 (30)  | 1,4e-27 (30)  | 8,0e-18 (30)  | 5,4e-6 (1)    |
| Sphere     | All-To-Random | 3,8e-25 (30)  | 9,9e-15 (30)  | 1,8e-9 (21)   | 2,3e-5 (0)    | 0,11 (0)      |
| Sphere     | All-To-All    | 1,6e-12 (30)  | 5,9e-12 (30)  | 1,6e-10 (30)  | 9,7e-8 (5)    | 1,2e-3 (0)    |
| Rosenbrock | All-To-Best   | 0,84 (0)      | 1,56 (0)      | 4,05 (0)      | 0,82 (0)      | 7,34 (0)      |
| Rosenbrock | All-To-Random | 2,90 (0)      | 1,73 (0)      | 2,81 (0)      | 9,66 (0)      | 149 (0)       |
| Rosenbrock | All-To-All    | 0,40 (0)      | 1,06 (0)      | 3,00 (0)      | 5,53 (0)      | 10,4 (0)      |
| Rastrigin  | All-To-Best   | 0 (30)        | 0,995 (6)     | 4,48 (0)      | 8,46 (0)      | 14,9 (0)      |
| Rastrigin  | All-To-Random | 0 (30)        | 7,6e-11 (16)  | 2,49 (0)      | 8,96 (0)      | 16,8 (0)      |
| Rastrigin  | All-To-All    | 6,5e-10 (30)  | 5,9e-9 (17)   | 1,49 (3)      | 2,49 (0)      | 5,75 (0)      |
| Schwefel   | All-To-Best   | 0 (30)        | 0 (17)        | 237 (3)       | 474 (0)       | 799 (0)       |
| Schwefel   | All-To-Random | 0 (30)        | 4,1e-12 (28)  | 5,7e-5 (0)    | 355 (0)       | 821 (0)       |
| Schwefel   | All-To-All    | 2,8e-9 (28)   | 1,5e-8 (12)   | 1,8e-7 (0)    | 59,2 (0)      | 218 (0)       |

![Citlivost na PRT](prt_sweep.png)

## 5. Vyhodnocení

**Sphere (unimodální).** Pořadí je jednoznačné a všechny rozdíly jsou průkazné: All-To-Best
(medián 8e-29) ≪ All-To-Random (1e-14) ≪ All-To-All (6e-12). Když je jediné minimum,
nejrychleji vede mířit vždy na nejlepšího; v ATR migrují jedinci často k horšímu leaderovi,
takže se větší část cest nezlepší. ATA je nejpomalejší na jedno ohodnocení, protože kolo stojí
2 430 FES (většina cest vede k jedincům, kteří nejsou lepší), takže za rozpočet stihne jen 41 kol.

**Multimodální funkce (Rastrigin, Schwefel).** Pořadí se obrací. ATB předčasně konverguje:
diverzita roje klesne na ≈ 10⁻¹⁰ už kolem 65 000 FES a dál se nemění (4.5), takže roj uvízne
v místním minimu. Na Rastriginu to znamená medián 0,995 (jen 6/30 běhů dosáhlo cíle), na Schweflu
je rozdělení vícevrcholové: 17 běhů najde optimum, ostatní končí na hodnotách ≈ 119 a ≈ 237
(viz boxplot; 237 je dvojnásobek 119, zřejmě tedy jedna, resp. dvě souřadnice v lokálním
minimu — nezkoumal jsem to přímo), proto medián 0, ale průměr 75. ATR drží
diverzitu o řády déle (≈ 4·10⁻⁹ místo 2·10⁻¹⁰ u Rastriginu) a na Schweflu dosáhne cíle ve
28/30 běhů (ATB 17/30, ATA 12/30), na Rastriginu v 16/30 (ATB 6/30). Rozdíly mezi ATB a ATR na
těchto dvou funkcích ale **nejsou po Holmově korekci průkazné** (p = 0,93); průkazně lepší je
ATR jen oproti ATA na Schweflu (p = 2,6e-8), protože ATA s NP = 10 stihne jen 41 kol.
Průměrný počet FES do cíle je u ATB nejnižší (32 – 44 tis.), ale počítá se jen z běhů, které cíle
dosáhly, a těch je u ATB na multimodálních funkcích méně.

**Rosenbrock.** Žádná strategie cíle nedosáhla (nejlepší medián 1,06 u ATA; ATB 1,56; ATR 1,73)
a rozdíly nejsou průkazné (p ≥ 0,29). Roj se dostane do údolí, ale pohyb po jeho dně pomocí
PRT po souřadnicích je pomalý. U ATB diverzita po zhruba 60 000 FES dokonce roste (4.5);
pravděpodobnou příčinou je přegenerování složek mimo oblast, které jedince vyhazuje z úzkého
údolí (příčinu jsem neověřoval).

**All-To-All.** Je nejdražší strategie a s rostoucím NP se rychle zhoršuje, protože kolo stojí
~NP². Při NP = 25 už jen 6 kol, při NP = 100 méně než jedno celé kolo — na Sphere medián vzroste
z 6e-12 (NP = 10) na 10 (NP = 100) (4.6). Při malé populaci (NP = 10) je ale i na multimodálních
funkcích konkurenceschopná (Rastrigin 17/30 cílů, nejlepší medián na Rosenbrocku).

**Velikost populace (4.6).** Při pevném MAXFES se víc FES vyplatí do počtu kol než do počtu
jedinců: u ATB a ATR na Sphere je nejlepší NP = 10 (1,8e-53, resp. 3,8e-35). Na multimodálních
funkcích ale potřebuje ATB aspoň NP = 25 – 50 (Rastrigin: NP = 10 → 2,49; NP = 50 → 1,3e-12;
Schwefel: NP = 10 → medián 237), jinak nemá dost diverzity. ATR je nejlepší pro NP = 10 – 25.
Doporučení ze slidů (min. 25 pro ATO/ATR, méně pro ATA) tedy v experimentu platí pro ATB; pro
ATR vychází dobře i menší populace.

**PRT (4.7).** V rozsahu 0,1 – 0,9 se výsledky s rostoucím PRT téměř monotónně zhoršují;
PRT = 0,1 dosáhlo cíle v 30/30 běhů u ATB i ATR na Rastriginu i Schweflu (PRT = 0,3: 6/30 a
16/30, resp. 17/30 a 28/30). **Pozor na interpretaci:** tři ze čtyř funkcí (Sphere, Rastrigin,
Schwefel) jsou separabilní a při D = 10 znamená PRT = 0,1 pohyb přibližně v jedné souřadnici
(minimálně v jedné je vynucen), tedy souřadnicové prohledávání, které takovým funkcím sedí.
Na nesepabilním Rosenbrocku není vliv PRT jednoznačný (ATB: 0,84 / 1,56 / 4,05 / 0,82 / 7,34;
ATA nejlépe při 0,1; ATR nejlépe při 0,3). Doporučené PRT = 0,3 ze slidů tedy není špatné,
ale na této sadě není optimální, a z výsledků nelze usuzovat, že PRT = 0,1 je lepší obecně.

**Shrnutí.** Na unimodální funkci vyhrává All-To-Best s velkým náskokem; na multimodálních je
spolehlivější All-To-Random (a při malé populaci All-To-All), ale rozdíly proti ATB jsou po
korekci na vícenásobné testování průkazné jen v několika případech (viz 4.3). Volba strategie je
tedy kompromis mezi rychlostí konvergence a udržením diverzity; u ATA k tomu přistupuje cena
kvadratická v NP.

## 6. Omezení
- Jeden pevný rozpočet (MAXFES = 100 000, D = 10) a jedna kombinace PathLength / Step; citlivost
  jsem zkoumal jen pro NP a PRT, ne pro Step a PathLength.
- Citlivost na NP a PRT je jednorozměrná (ostatní parametry pevné), takže neodhaluje interakce
  (např. nejlepší PRT může záviset na NP).
- Volby z 3.1 (resamplování mimo oblast, vynucená jednička v PRTVectoru, start cesty v t = Step)
  mohou výsledky ovlivnit; nezkoumal jsem, jak moc.
- Test pokrývá jen čtyři funkce, z toho tři separabilní.
