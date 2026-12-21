# machine-learning-madrid-air-quality

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/simicanastasija/machine-learning-madrid-air-quality/blob/main/notebooks/madrid_air_quality.ipynb)

Projekat 1: procena koncentracije PM2.5 u Madridu. Sav kod je u `notebooks/madrid_air_quality.ipynb`.

## Problem i podela

Cilj je da se proceni koncentracija PM2.5 (kolona `object_pm2_5`, u ug/m3) na osnovu ostalih merenja sa iste stanice u istom trenutku. Predvidja se broj, pa je ovo regresija, i to visestruka regresija jer ima vise ulaza a jedan numericki izlaz. Prvi model ce biti visestruka linearna regresija.

Podaci su podeljeni po vremenu: prvih 80% merenja ide u trening, poslednjih 20% u test (granica je 13.12.2024 u 00:32). Posle ciscenja trening ima 24097 redova, a test 5941.

- podaci: Madrid Air Quality Dataset sa Kaggle-a (zhenruiweng), 30627 merenja sa 15 stanica, od 25.11. do 17.12.2024, otprilike na svakih 15 minuta
- jedan red: jedno merenje jedne stanice u jednom trenutku
- ulazi: PM10, NO2, SO2, O3, temperatura, vlaznost, stanica i vreme (sat u danu, vikend); CO je izbacen posle provere (vidi Izbor atributa)
- zasto: PM2.5 je jedan od najstetnijih zagadjivaca, a njegovo merenje nije uvek dostupno, pa model radi kao "virtuelni senzor"
- zasto po vremenu: model se uci na proslosti a koristi za buducnost, a merenja iste stanice u razmaku od 15 minuta su skoro ista (korelacija 0.96), pa bi nasumicna podela dala prejak rezultat
- test se odvaja pre svake analize, a medijane, parametri skaliranja i spisak stanica racunaju se samo na treningu (da ne bi doslo do curenja podataka)
- validacija: za izbor modela trening se deli po vremenu sa `TimeSeriesSplit` (5 podela, razmak od 60 redova, oko 1 sat), a test sluzi za zavrsnu ocenu (rezultati na testu su vidjeni i tokom eksperimenata sa stacking-om, pa ocena moze biti malo previse optimisticna)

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
- `object_pm2_5` - za sada bez promene (log cilja se proba kod modela)

### Kodiranje kategorickih atributa
- `topic` - one-hot, 15 kolona (stanice nemaju redosled, a PM2.5 se razlikuje po stanicama)

### Izvedeni atributi
- `sat_sin`, `sat_cos` - iz `timestamp` (PM2.5 ima dnevni ritam, sat na krugu da bi 23h i 0h bili blizu)
- `vikend` - iz `timestamp` (drugaciji saobracaj vikendom, ali u treningu su samo 2 vikenda)
- ne prave se PM2.5 iz proslog merenja ni odnos PM2.5/PM10 (koriste cilj, to bi bilo curenje)

### Izbor atributa
- `object_co` - ne ulazi u model: skoro nema vezu sa PM2.5 (Spearman -0.01), a na validaciji po vremenu su i linearna regresija i Gradient Boosting bez njega malo bolji (1.871 -> 1.856 i 2.165 -> 2.151)

Svi koraci koji uce nesto iz podataka su u jednom `ColumnTransformer`-u koji se fit-uje samo na treningu. Posle pripreme ima 24 ulazne kolone.
