# Blackjack MLOps – mit lépjek?

Stratégiai tanácsadó modell blackjackhez: a kezdő helyzetből megmondja, mit lépjen
a játékos (lapot kér, megáll, dupláz, splittel, felad). Teljes MLOps-folyamattal
(DVC, MLflow, pytest, CI/CD).

## Cél

- **Üzleti cél:** a játékos minden leosztásban a legjobb lépést válassza, így
  minimalizálja a ház előnyét.
- **ML-cél:** többosztályos klasszifikáció: a játékos **első döntésének** előrejelzése
  a kezdő helyzetből (két kezdőlap, az osztó felfordított lapja, count).
- **A címkék forrása:** az adatban a játékos mindig az alapstratégiát követi, ami count
  nélkül a matematikailag optimális játék, így a modell az optimális lépéseket tanulja.
- **Korlát:** csak a ténylegesen meghozott döntések kimenetelét ismerjük, ezért a modell
  nem szárnyalhatja túl az alapstratégiát, és ahol eltér tőle, ott a nyereség nem mérhető.

## Adat

- [50 Million Blackjack Hands](https://www.kaggle.com/datasets/dennisho/blackjack-hands):
  szimulált, 8 paklis cipő, 3,89 GB. Az adat nincs a repóban, a DVC kezeli.
- **Bemenet:** `dealer_up`, `initial_hand` (lapok, összeg, soft, pár), `true_count`,
  `run_count`, `cards_remaining`
- **Célváltozó:** `first_action`, az `actions_taken` első lépése (H, S, D, P, R),
  a biztosításról szóló döntés (N) nélkül
- **Kiszűrve:** döntés nélküli körök (osztói blackjack `[[]]`, játékosi blackjack)
- **Kizárt oszlopok (data leakage):** `dealer_final`, `dealer_final_value`, `player_final`,
  `player_final_value`, `win`, mert csak a kör végén ismertek
- **Mintavétel:** a teljes fájl nem fér a memóriába, ezért teljes cipőket veszünk mintának
- **Felosztás:** `shoe_id` szerint csoportosítva


## Célváltozó

- `H` (*Hit*) – lapot kér
- `S` (*Stand*) – megáll
- `D` (*Double*) – dupláz (megduplázza a tétet és pontosan egy lapot húz)
- `P` (*Split*) – kettéoszt (azonos értékű párt két külön kézre oszt)
- `R` (*Surrender*) – feladja a kört (a tét felének megtartásával)

## Értékelés

- **ML-metrikák:** macro-F1 (fő, mert a ritka lépések is számítanak: split, surrender),
  osztályonkénti recall, accuracy, confusion matrix; baseline: mindig a leggyakoribb lépés
- **Üzleti metrika:** a modell egyezése az optimális stratégiával, valamint az átlagos
  nyereség azokon a leosztásokon, ahol egyezik
- **Kísérletek:** nyers lapok vs. tervezett feature-ök; modellkomplexitás
  (mekkora modell kell az alapstratégia megtanulásához?)

## Környezet

Python 3.14 (lásd `.python-version`)

```bash
git clone https://github.com/Vakair/blackjack-mlops.git
cd blackjack-mlops
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux:    source .venv/bin/activate
pip install -r requirements.txt
nbstripout --install
```

### Adat letöltése

```bash
dvc pull   # ha eléred a DVC remote-ot
# vagy közvetlenül a Kaggle-ről (kaggle.json szükséges):
kaggle datasets download -d dennisho/blackjack-hands -p data/raw --unzip
dvc status # ellenőrzi, hogy a letöltött fájl megegyezik a verziózottal
```

## Projektstruktúra

```
data/        # a DVC kezeli, nincs a gitben
notebooks/   # EDA, kimenetek nélkül commitolva
src/         # Python-csomag (futtatás: python -m src.main)
tests/
configs/
```