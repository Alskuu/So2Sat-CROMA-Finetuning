"""Nouvelle validation et nouveau test So2Sat-LCZ42 par VILLES ENTIÈRES.

Dans les fichiers officiels, validation.h5 et testing.h5 contiennent les mêmes 10 villes, coupées en deux : la validation
ne mesure donc pas la généralisation à une ville jamais vue. On regroupe les deux moitiés de chaque ville, puis on répartit
les villes entières.

Règle (fixée sur les seules métadonnées du train, sans score de modèle ni label du test) :
  une ville va dans le TEST si elle est à >= SEUIL_KM de toute ville du train (villes de >= 100 patches),
  sinon en VALIDATION. Positions tirées de tfw + epsg.

  Nairobi    3 529 km (Le Caire)      test        | Mumbai          889 km (Karachi)       validation
  Jakarta    2 791 km (Quezon)        test        | Sydney          711 km (Melbourne)     validation
  Santiago   2 595 km (São Paulo)     test        | San Francisco   559 km (Los Angeles)   validation
  Téhéran    1 919 km (Karachi)       test        | Munich          231 km (Zurich)        validation
  Moscou     1 608 km (Berlin)        test        | Guangzhou       103 km (Shenzhen)      validation

Écrit dans le dossier So2Sat (SO2SAT_DIR, par défaut ../data) :
  validation_villes.h5 / validation_villes_geo.h5, testing_villes.h5 / testing_villes_geo.h5 (même format que les
  originaux, lisibles tels quels par dataset.So2SatDataset), et split_villes.csv (traçabilité ligne à ligne).
Les fichiers originaux ne sont pas modifiés. Le nouveau test reste verrouillé jusqu'à l'évaluation finale.

Usage : python split_villes.py
"""
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from pyproj import Transformer

DOSSIER = Path(os.environ.get("SO2SAT_DIR", Path(__file__).resolve().parent.parent / "data"))
SEUIL_KM = 1500
MIN_PATCHES_TRAIN = 100
VILLE_OBLIGATOIRE_TEST = "nairobi"
ORIGINES = ["validation", "testing"]
NOUVEAUX = {"validation": "validation_villes", "test": "testing_villes"}
MORCEAU = 2000            # lignes copiées à la fois (sen1 + sen2 en float64 : environ 0,2 Go)


def villes_et_positions(split):
    """(tableau des villes ligne à ligne, DataFrame ville / n / lon / lat au centre médian des patches)."""
    with h5py.File(DOSSIER / f"{split}_geo.h5", "r") as f:
        villes = np.array([v.decode().strip() for v in f["city"][:]])
        epsg, tfw = f["epsg"][:, 0], f["tfw"][:]
    lignes = []
    for v in np.unique(villes):
        dans = villes == v
        code = int(np.bincount(epsg[dans]).argmax())
        x, y = np.median(tfw[dans & (epsg == code), 4]), np.median(tfw[dans & (epsg == code), 5])
        if code > 32700 and y < 0:                 # zone UTM sud : false northing
            y += 10_000_000
        lon, lat = Transformer.from_crs(code, 4326, always_xy=True).transform(x, y)
        lignes.append((v, int(dans.sum()), lon, lat))
    return villes, pd.DataFrame(lignes, columns=["ville", "n", "lon", "lat"])


def distance_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def affectation():
    _, train = villes_et_positions("training")
    train = train[train["n"] >= MIN_PATCHES_TRAIN].reset_index(drop=True)
    _, candidats = villes_et_positions("validation")
    lignes = []
    for r in candidats.itertuples():
        d = distance_km(r.lon, r.lat, train["lon"].to_numpy(), train["lat"].to_numpy())
        i = int(np.argmin(d))
        lignes.append({"ville": r.ville, "plus_proche_train": train["ville"][i], "distance_km": round(float(d[i])),
                       "split": "test" if d[i] >= SEUIL_KM else "validation"})
    table = pd.DataFrame(lignes).sort_values("distance_km", ascending=False).reset_index(drop=True)
    assert table.loc[table["ville"] == VILLE_OBLIGATOIRE_TEST, "split"].item() == "test", "Nairobi doit être en test"
    return table


def ecrire(nouveau, villes_gardees, villes_par_origine):
    """Copie, morceau par morceau, les lignes des villes gardées des deux fichiers d'origine vers le nouveau fichier."""
    selections = {o: np.flatnonzero(np.isin(villes_par_origine[o], villes_gardees)) for o in ORIGINES}
    total = sum(len(s) for s in selections.values())
    trace = []
    with h5py.File(DOSSIER / f"{nouveau}.h5", "w") as img, h5py.File(DOSSIER / f"{nouveau}_geo.h5", "w") as geo:
        sortie = {}
        with h5py.File(DOSSIER / f"{ORIGINES[0]}.h5", "r") as f, h5py.File(DOSSIER / f"{ORIGINES[0]}_geo.h5", "r") as g:
            for cle in ("sen1", "sen2", "label"):
                sortie[cle] = img.create_dataset(cle, (total,) + f[cle].shape[1:], dtype=f[cle].dtype,
                                                 chunks=(1,) + f[cle].shape[1:])
            for cle in ("city", "epsg", "tfw"):
                sortie[cle] = geo.create_dataset(cle, (total,) + g[cle].shape[1:], dtype=g[cle].dtype)
        position = 0
        for origine in ORIGINES:
            sel = selections[origine]
            with h5py.File(DOSSIER / f"{origine}.h5", "r") as f, h5py.File(DOSSIER / f"{origine}_geo.h5", "r") as g:
                for debut in range(0, len(sel), MORCEAU):
                    lignes = sel[debut:debut + MORCEAU]          # indices croissants : exigé par h5py
                    fin = position + len(lignes)
                    for cle in ("sen1", "sen2", "label"):
                        sortie[cle][position:fin] = f[cle][lignes]
                    for cle in ("city", "epsg", "tfw"):
                        sortie[cle][position:fin] = g[cle][lignes]
                    position = fin
            trace.append(pd.DataFrame({"fichier_origine": origine, "ligne_origine": sel,
                                       "ville": villes_par_origine[origine][sel], "nouveau_fichier": nouveau}))
            print(f"  {nouveau} : {origine} copié ({len(sel)} lignes)")
    trace = pd.concat(trace, ignore_index=True)
    trace["nouvelle_ligne"] = np.arange(len(trace))
    return trace


def verifier(trace, rng):
    """Une ligne au hasard par nouveau fichier : identique à l'original (sen2, label, tfw, ville)."""
    for nouveau, t in trace.groupby("nouveau_fichier"):
        for r in t.sample(3, random_state=rng.integers(1_000_000)).itertuples():
            with h5py.File(DOSSIER / f"{nouveau}.h5", "r") as n, h5py.File(DOSSIER / f"{r.fichier_origine}.h5", "r") as o:
                assert np.array_equal(n["sen2"][r.nouvelle_ligne], o["sen2"][r.ligne_origine])
                assert np.array_equal(n["label"][r.nouvelle_ligne], o["label"][r.ligne_origine])
            with h5py.File(DOSSIER / f"{nouveau}_geo.h5", "r") as n, \
                    h5py.File(DOSSIER / f"{r.fichier_origine}_geo.h5", "r") as o:
                assert np.array_equal(n["tfw"][r.nouvelle_ligne], o["tfw"][r.ligne_origine])
                assert n["city"][r.nouvelle_ligne] == o["city"][r.ligne_origine]
    print("Contrôle ligne à ligne : OK")


if __name__ == "__main__":
    table = affectation()
    print(table.to_string(index=False))
    villes_par_origine = {o: villes_et_positions(o)[0] for o in ORIGINES}
    par_split = {s: table.loc[table["split"] == s, "ville"].tolist() for s in NOUVEAUX}
    assert not set(par_split["validation"]) & set(par_split["test"]), "une ville est dans les deux splits"
    assert set(par_split["validation"]) | set(par_split["test"]) == set(table["ville"])

    trace = pd.concat([ecrire(NOUVEAUX[s], par_split[s], villes_par_origine) for s in NOUVEAUX], ignore_index=True)
    attendu = sum(len(v) for v in villes_par_origine.values())
    assert len(trace) == attendu, (len(trace), attendu)
    trace.to_csv(DOSSIER / "split_villes.csv", index=False)
    print(pd.crosstab(trace["ville"], trace["nouveau_fichier"]))
    verifier(trace, np.random.default_rng(0))
