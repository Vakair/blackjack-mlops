# Blackjack MLOps – mit lépjek?
 
Stratégiai tanácsadó modell blackjackhez: a kezdő helyzetből megmondja, mit lépjen a játékos (lapot kér, megáll, dupláz, splittel, felad). Teljes MLOps-folyamattal (DVC, MLflow, pytest, CI/CD).
 
## Cél
 
* **Üzleti cél:** a játékos minden leosztásban a legjobb lépést válassza, így minimalizálja a ház előnyét.
* **ML-cél:** többosztályos klasszifikáció: a játékos első döntésének előrejelzése a kezdő helyzetből (két kezdőlap, az osztó felfordított lapja, count).
* **A címkék forrása:** az adatban a játékos mindig az alapstratégiát követi, ami count nélkül a matematikailag optimális játék, így a modell az optimális lépéseket tanulja.
* **Korlát:** csak a ténylegesen meghozott döntések kimenetelét ismerjük, ezért a modell nem szárnyalhatja túl az alapstratégiát, és ahol eltér tőle, ott a nyereség nem mérhető.
 
## Adat
 
* [50 Million Blackjack Hands](https://www.kaggle.com/datasets/dennisho/blackjack-hands): szimulált, 8 paklis cipő, 3,89 GB. Az adat nincs a repóban, a DVC kezeli.
* **Bemenet:** `dealer_up`, `initial_hand` (lapok, összeg, soft, pár), `true_count`, `run_count`, `cards_remaining`
* **Célváltozó:** `first_action`, az `actions_taken` első lépése (H, S, D, P, R), a biztosításról szóló döntés (N) nélkül
* **Kiszűrve:** döntés nélküli körök (osztói blackjack `[[]]`, játékosi blackjack)
* **Kizárt oszlopok (data leakage):** `dealer_final`, `dealer_final_value`, `player_final`, `player_final_value`, mert csak a kör végén ismertek. A `win` csak az üzleti kiértékeléshez marad meg, feature-ként nem használjuk.
* **Mintavétel:** a teljes fájl nem fér a memóriába, ezért teljes cipőket veszünk mintának
* **Felosztás:** `shoe_id` szerint csoportosítva
 
## Célváltozó
 
* `H` (Hit) – lapot kér
* `S` (Stand) – megáll
* `D` (Double) – dupláz (megduplázza a tétet és pontosan egy lapot húz)
* `P` (Split) – kettéoszt (azonos értékű párt két külön kézre oszt)
* `R` (Surrender) – feladja a kört (a tét felének megtartásával)
 
## Értékelés
 
* **ML-metrikák:** macro-F1 (fő, mert a ritka lépések is számítanak: split, surrender), osztályonkénti recall, accuracy, confusion matrix; baseline: mindig a leggyakoribb lépés
* **Üzleti metrika:** a modell egyezése az optimális stratégiával, valamint az átlagos nyereség azokon a leosztásokon, ahol egyezik
* **Kísérletek:** nyers lapok vs. tervezett feature-ök; modellkomplexitás (mekkora modell kell az alapstratégia megtanulásához?)
 
## Környezet
 
Python 3.14 (lásd `.python-version`)
 
```
git clone https://github.com/Vakair/blackjack-mlops.git
cd blackjack-mlops
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux:    source .venv/bin/activate
pip install -r requirements.txt
nbstripout --install
pre-commit install
```
 
## Adat letöltése
 
```
dvc pull   # ha eléred a DVC remote-ot
# vagy közvetlenül a Kaggle-ről (kaggle.json szükséges):
kaggle datasets download -d dennisho/blackjack-hands -p data/raw --unzip
dvc status # ellenőrzi, hogy a letöltött fájl megegyezik a verziózottal
```
 
## Használat
 
```
dvc repro                                        # adatfeldolgozás (params.yaml szerint)
mlflow server --host 127.0.0.1 --port 5000       # külön terminálban, nyitva hagyva
python -m src.main train --help                  # a tanítás összes beállítása
pytest                                           # tesztek
```
 
## Kísérletek (MLflow)
 
A tracking adatok (paraméterek, metrikák, ábrák, modellek) a GitHub Release-ben érhetők el: Releases → MLflow tracking data → `mlflow_tracking.zip`. Csomagold ki a projekt gyökerébe, futtasd az `mlflow server --host 127.0.0.1 --port 5000` parancsot, majd nyisd meg a http://127.0.0.1:5000 címet. Minden futáshoz tartozik egy `git.commit` és egy `dvc.data_hash` tag, így visszakövethető, melyik kód- és adatverzió készítette.
 
**Adatverziók:** `data-v1` (minden 50. cipő, ~1M sor) és `data-v2` (minden 25. cipő, ~2M sor). Visszaállítás: `git checkout data-v1 -- params.yaml dvc.lock`, majd `dvc checkout`.
 
**A futások újrafuttatása** (a seed rögzített, ezért az eredmény azonos): `python -m src.main train --run-name <név>` + az alábbi paraméterek. Ahol nincs `--model`, ott LightGBM fut (ez az alapértelmezés).
 
| Futás | Adat | Paraméterek | val macro-F1 |
|---|---|---|---|
| 01_dummy_baseline | v1 | `--model dummy` | 0,1195 |
| 02_logreg_raw | v1 | `--model logreg --feature-set raw` | 0,4011 |
| 03_logreg_engineered | v1 | `--model logreg` | 0,6839 |
| 04_lgbm_default | v1 | `--n-estimators 100 --num-leaves 31` | 1,0000 |
| 05_lgbm_balanced_tuned | v1 | `--n-estimators 200 --num-leaves 63 --learning-rate 0.05 --class-weight balanced` | 1,0000 |
| 06_lgbm_tiny | v1 | `--num-leaves 4 --n-estimators 20` | 0,9197 |
| 07_lgbm_small | v1 | `--num-leaves 8 --n-estimators 50` | 1,0000 |
| 08_lgbm_raw | v1 | `--feature-set raw --n-estimators 100` | 0,9999 |
| 09_final_lgbm_small | v1 | `--num-leaves 8 --n-estimators 50 --evaluate-test` | 1,0000 |
| 10_final_lgbm_small_data_v2 | v2 | `--num-leaves 8 --n-estimators 50 --evaluate-test` | 0,9983 |
| 13_final_lgbm_data_v2 | v2 | `--num-leaves 31 --n-estimators 100 --evaluate-test` | 1,0000 |
 
## Eredmények és gyengeségek
 
**Végső modell:** `13_final_lgbm_data_v2` (LightGBM, 31 levél, 100 fa, data-v2). Test accuracy és macro-F1: 1,0000. Átlagos nyereség leosztásonként: −0,0307, vagyis tökéletes alapstratégia mellett is a ház nyer.
 
* A modell egy fix szabálytáblázatot tanul meg. Csak néhány száz különböző helyzet van, és mindegyik szerepel a train halmazban, így sosem látott helyzetre nem lett tesztelve.
* Nem lehet jobb az alapstratégiánál: a többi lépés kimenetelét nem ismerjük.
* A count kihasználatlan: az igazi előny (count alapú eltérések, tétméretezés) ebből az adatból nem tanulható meg.
* Csak az első döntést modellezzük, a lapkérés utániakat nem.
* A v2-n a kis modell (8 levél) a ritkább helyzeteket már nem tanulta meg hibátlanul. A megfelelő modellméret az adattól függ.
 
## Projektstruktúra
 
```
data/                  # a DVC kezeli, nincs a gitben
notebooks/             # EDA, kimenetek nélkül commitolva
src/                   # data, validation, train, main (CLI), utils
tests/                 # pytest tesztek
dvc.yaml, params.yaml  # DVC-pipeline és paraméterei
pyproject.toml         # Ruff- és pytest-beállítások
```
 