# machine-learning-madrid-air-quality

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/simicanastasija/machine-learning-madrid-air-quality/blob/main/notebooks/madrid_air_quality.ipynb)

Projekat 1: procena koncentracije PM2.5 u Madridu. Sav kod je u `notebooks/madrid_air_quality.ipynb`.

## Pokretanje

Najlakse je preko Colab dugmeta iznad, pa Runtime > Run all. Podaci se tada sami ucitavaju sa GitHub-a.

Lokalno:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyterlab
jupyter lab notebooks/madrid_air_quality.ipynb
```

Zatim Run > Run All Cells. Celije se izvrsavaju redom, a cela sveska traje oko 15 do 20 minuta.

Za ponavljanje eksperimenta: `random_state=42` za modele, pretrage i bootstrap, validacija `TimeSeriesSplit(n_splits=5, gap=60)`, test je poslednjih 20% merenja po vremenu. Provereno sa scikit-learn 1.9.1, pandas 3.1.2 i numpy 2.5.5. Sa drugim verzijama ili operativnim sistemom moguce su male razlike (najvise kod KNN).

## Problem i podela

Cilj je da se proceni koncentracija PM2.5 (kolona `object_pm2_5`, u ug/m3) na osnovu ostalih merenja sa iste stanice u istom trenutku. Predvidja se broj, pa je ovo regresija, i to visestruka regresija jer ima vise ulaza a jedan numericki izlaz. Porede se referentni model, vise pojedinacnih modela i ansambli (Random Forest, boosting i stacking).

Podaci su podeljeni po vremenu: prvih 80% merenja ide u trening, poslednjih 20% u test (granica je 13.12.2024 u 00:32). Posle ciscenja trening ima 24097 redova, a test 5941.

- podaci: Madrid Air Quality Dataset sa Kaggle-a (zhenruiweng), 30627 merenja sa 15 stanica, od 25.11. do 17.12.2024, otprilike na svakih 15 minuta
- jedan red: jedno merenje jedne stanice u jednom trenutku
- ulazi: PM10, NO2, SO2, O3, temperatura, vlaznost, stanica i vreme (sat u danu, vikend); CO je izbacen posle provere (vidi Izbor atributa)
- zasto: PM2.5 je jedan od najstetnijih zagadjivaca, a njegovo merenje nije uvek dostupno, pa model radi kao "virtuelni senzor"
- zasto po vremenu: model se uci na proslosti a koristi za buducnost, a merenja iste stanice u razmaku od 15 minuta su skoro ista (korelacija 0.96), pa bi nasumicna podela dala prejak rezultat
- test se odvaja pre svake analize, a medijane, parametri skaliranja i spisak stanica racunaju se samo na treningu (da ne bi doslo do curenja podataka)
- validacija: za izbor modela trening se deli po vremenu sa `TimeSeriesSplit` (5 podela, razmak od 60 redova, oko 1 sat), a test sluzi za zavrsnu ocenu (rezultati na testu su vidjeni i tokom eksperimenata sa stacking-om i pre konacnog izbora ansambla, pa ocena moze biti malo previse optimisticna)

## Priprema podataka

### Ciscenje
- `timestamp` - iz teksta u datum i vreme (treba za podelu po vremenu i za sat i vikend)
- `topic` - iz broja u tekst (oznaka stanice, nije velicina)
- svi redovi - obrisano 211 ponovljenih merenja (stanica poslala isto merenje dva puta, vecinom 28.11.)
- `object_pm2_5` - obrisano 190 redova gde je PM2.5 > PM10 (fizicki nemoguce, pogresan cilj)
- `object_co` - vrednosti manje od 0 i vece od 500 postale NaN (negativne nisu moguce, iznad 500 su izolovani skokovi)
- `object_dew` - izbacena (u 3.8% redova veca od temperature, ne slaze se sa temp i hum)
- `object_lat`, `object_lon` - izbacene (iste za celu stanicu, isto sto i `topic`)
- `object_temp` - negativne vrednosti ostaju (pravi jutarnji mraz od 8. do 12.12.)
- `object_pm2_5`, `object_pm10` - visoke vrednosti ostaju (stvarna epizoda zagadjenja od 29.11. do 2.12.)

### Nedostajuce vrednosti
- `object_pm2_5` - nema nedostajucih (cilj se ne popunjava)
- `object_so2`, `object_co`, `object_temp`, `object_o3`, `object_pm10` - popunjene medijanom iz treninga (fali do 1.5%, raspodele su iskosene pa je medijana bolja od proseka)

### Transformacija numerickih atributa
- `object_pm10`, `object_no2`, `object_co`, `object_so2`, `object_o3` - log(1 + x) pa StandardScaler (dug desni rep i razliciti opsezi)
- `object_temp`, `object_hum` - samo StandardScaler (nisu iskosene, temperatura ima i negativne vrednosti)
- `object_pm2_5` - ne menja se u pripremi, a linearni model (Ridge) uci log(1 + PM2.5)

### Kodiranje kategorickih atributa
- `topic` - one-hot, 15 kolona (stanice nemaju redosled, a PM2.5 se razlikuje po stanicama)

### Izvedeni atributi
- `sat_sin`, `sat_cos` - iz `timestamp` (PM2.5 ima dnevni ritam, sat na krugu da bi 23h i 0h bili blizu)
- `vikend` - iz `timestamp` (drugaciji saobracaj vikendom, ali u treningu su samo 2 vikenda)
- ne prave se PM2.5 iz proslog merenja ni odnos PM2.5/PM10 (koriste cilj, to bi bilo curenje)

### Izbor atributa
- `object_co` - ne ulazi u model: skoro nema vezu sa PM2.5 (Spearman -0.01), a na validaciji po vremenu su i linearna regresija i Gradient Boosting bez njega malo bolji (1.871 -> 1.856 i 2.165 -> 2.151)

Svi koraci koji uce nesto iz podataka su u jednom `ColumnTransformer`-u koji se fit-uje samo na treningu. Posle pripreme ima 24 ulazne kolone.

## Rezultati

Glavna metrika je MAE u ug/m3 (manje je bolje). Dva modela za test izabrana su po validaciji.

| model | atributa | MAE validacija | MAE test |
|---|---|---|---|
| baseline (medijana) | - | 6.76 | 4.84 |
| Ridge sa log cilja (najbolji pojedinacni) | 24 | 1.83 | 2.87 |
| stacking: Ridge + Gradient Boosting, uz RFE (najbolji ansambl) | 12 | 1.78 | 2.55 |

- razlika na testu je 0.32 u korist stacking-a, 95% interval poverenja je [0.11, 0.58] (blok-bootstrap, blokovi od 6 sati); sa blokovima od 24 sata interval malo obuhvata nulu
- cela razlika dolazi sa 14. i 15.12., a ostalih dana su modeli skoro isti
- redukcija atributa (RFE) pomaze stacking-u, a Ridge-u ne
- najvazniji ulaz je PM10: bez njega MAE Ridge-a na validaciji raste sa 1.83 na 3.44
- oba modela potcenjuju visoko zagadjenje, pa nisu dovoljno dobri za upozorenja
- iz testa je ciscenjem izbaceno 188 merenja sa PM2.5 > PM10; sa njima bi MAE stacking-a bio 2.81
