"""
Occupation du sol à 10 m sur un patch So2Sat : de quoi décrire les LCZ naturelles (A à G).

  1. classes_patch()  : la grille 32 x 32 des classes d'un produit, calée pixel à pixel sur l'image sen2
  2. fractions()      : la part du patch occupée par chaque classe, sous des noms communs aux trois produits
  3. fractions_patch(): les deux étapes, avec un cache sur disque

Trois produits, tous dans Earth Engine, tous à 10 m (la résolution de So2Sat) :

  - "esa"  : ESA WorldCover v200 (2021) ; v100 pour 2020. 11 classes, dont arbustes, herbe et mangroves.
             https://developers.google.com/earth-engine/datasets/catalog/ESA_WorldCover_v200 (CC BY 4.0)
  - "esri" : Esri / Impact Observatory 10m Annual Land Use Land Cover, une carte par an depuis 2017.
             9 classes : pas d'arbustes séparés, herbe et arbustes sont regroupés dans « rangeland ».
             https://gee-community-catalog.org/projects/S2TSLULC/ (CC BY 4.0)
  - "dw"   : Dynamic World, classe la plus fréquente de l'année (voir demo_dynamicworld_patch.py).

Les images So2Sat datent d'environ 2017 : ESA (2020-2021) est la plus récente et peut avoir changé
depuis ; Esri et Dynamic World existent pour 2017.

Différence avec demo_dynamicworld_patch.py : on ne passe pas par une emprise lon/lat. La grille est
demandée directement dans la projection UTM du patch, avec son coin nord-ouest (x0, y0) : chaque pixel
de la carte est exactement un pixel de sen2 (ligne 0 = nord).

Dépendances : pip install earthengine-api numpy
"""
import pickle
from functools import lru_cache
from pathlib import Path

import ee
import numpy as np

from connexion_ee import initialiser_ee

PIXELS, TAILLE_PX = 32, 10
SANS_DONNEE = 255
DOSSIER_CACHE = Path(__file__).parent / "cache" / "worldcover"

# Noms communs aux trois produits (en français, sans accents pour servir de noms de colonnes)
NOMS = ["arbres", "arbustes", "herbe", "cultures", "bati", "sol_nu", "eau",
        "zones_humides", "mangroves", "neige", "nuages"]

# Code du produit -> nom commun
LEGENDES = {
    "esa": {10: "arbres", 20: "arbustes", 30: "herbe", 40: "cultures", 50: "bati", 60: "sol_nu",
            70: "neige", 80: "eau", 90: "zones_humides", 95: "mangroves", 100: "herbe"},  # 100 = mousses, lichens
    "esri": {1: "eau", 2: "arbres", 4: "zones_humides", 5: "cultures", 7: "bati", 8: "sol_nu",
             9: "neige", 10: "nuages", 11: "herbe"},           # 11 = rangeland : herbe ET arbustes
    "dw": {0: "eau", 1: "arbres", 2: "herbe", 3: "zones_humides", 4: "cultures", 5: "arbustes",
           6: "bati", 7: "sol_nu", 8: "neige"},
}
ANNEES = {"esa": (2020, 2021), "esri": tuple(range(2017, 2025)), "dw": tuple(range(2016, 2026))}


def _image(produit, annee, zone):
    """Image Earth Engine d'une bande, entière, SANS_DONNEE là où il n'y a rien.

    Pour Dynamic World, la collection est filtrée sur `zone` : sinon le mode porterait sur le monde entier.
    """
    if produit == "esa":
        version = {2020: "v100", 2021: "v200"}[annee]
        image = ee.ImageCollection(f"ESA/WorldCover/{version}").first().select("Map")
    elif produit == "esri":
        image = (ee.ImageCollection("projects/sat-io/open-datasets/landcover/ESRI_Global-LULC_10m_TS")
                 .filterDate(f"{annee}-01-01", f"{annee + 1}-01-01").mosaic().select("b1"))
    elif produit == "dw":
        image = (ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(zone)
                 .filterDate(f"{annee}-01-01", f"{annee + 1}-01-01")
                 .select("label").reduce(ee.Reducer.mode()))
    else:
        raise ValueError(f"produit inconnu : {produit}")
    return image.unmask(SANS_DONNEE).toUint8().rename("classe")


@lru_cache(maxsize=None)
def classes_patch(epsg, x0, y0, produit, annee):
    """Étape 1 : grille 32 x 32 des codes du produit, ligne 0 = nord.

    (x0, y0) = coin nord-ouest du patch en mètres, dans la zone UTM `epsg` (false northing déjà corrigé).
    """
    initialiser_ee()
    zone = ee.Geometry.Rectangle([x0, y0 - PIXELS * TAILLE_PX, x0 + PIXELS * TAILLE_PX, y0],
                                 f"EPSG:{int(epsg)}", False)
    image = _image(produit, annee, zone)
    grille = ee.data.computePixels({
        "expression": image,
        "fileFormat": "NUMPY_NDARRAY",
        "grid": {
            "dimensions": {"width": PIXELS, "height": PIXELS},
            "affineTransform": {"scaleX": TAILLE_PX, "shearX": 0, "translateX": float(x0),
                                "shearY": 0, "scaleY": -TAILLE_PX, "translateY": float(y0)},
            "crsCode": f"EPSG:{int(epsg)}",
        },
    })
    return np.array(grille["classe"]).astype(np.uint8)


def fractions(grille, produit):
    """Étape 2 : part de chaque classe (noms communs), sur les pixels avec donnée ; + part sans donnée."""
    legende = LEGENDES[produit]
    valides = grille != SANS_DONNEE
    n = int(valides.sum())
    parts = {nom: 0.0 for nom in NOMS}
    if n:
        codes, comptes = np.unique(grille[valides], return_counts=True)
        for code, compte in zip(codes, comptes):
            nom = legende.get(int(code))
            if nom is not None:
                parts[nom] += float(compte) / n
    parts["sans_donnee"] = 1 - n / int(grille.size)
    return parts


def fractions_patch(epsg, x0, y0, produit, annee):
    """Étape 3 : grille et fractions d'un patch, gardées dans cache/worldcover/ (une requête par patch)."""
    DOSSIER_CACHE.mkdir(parents=True, exist_ok=True)
    fichier = DOSSIER_CACHE / f"{int(epsg)}_{x0:.0f}_{y0:.0f}_{produit}{annee}.pkl"
    if fichier.exists():
        grille = pickle.loads(fichier.read_bytes())
    else:
        grille = classes_patch(int(epsg), float(x0), float(y0), produit, annee)
        fichier.write_bytes(pickle.dumps(grille))
    return grille, fractions(grille, produit)


if __name__ == "__main__":
    import sys
    import h5py

    # Deux patchs du train : un d'eau (LCZ G) et un de forêt dense (LCZ A), pris au hasard
    dossier = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parents[2] / "data"
    with h5py.File(dossier / "training.h5", "r") as f:
        classes = np.argmax(f["label"][:], axis=1)
    with h5py.File(dossier / "training_geo.h5", "r") as f:
        tfw, epsg = f["tfw"][:], f["epsg"][:, 0]
    rng = np.random.default_rng(0)
    for lcz, k in [("A", 10), ("G", 16)]:
        i = int(rng.choice(np.flatnonzero(classes == k)))
        x0 = tfw[i, 4] - TAILLE_PX / 2                         # world file : centre du pixel NO -> coin
        y0 = tfw[i, 5] + TAILLE_PX / 2
        if 32701 <= epsg[i] <= 32760 and y0 < 0:
            y0 += 10_000_000
        print(f"\n=== LCZ {lcz} (ligne {i}, EPSG {epsg[i]}) ===")
        for produit, annee in [("esa", 2021), ("esri", 2017), ("dw", 2017)]:
            _, parts = fractions_patch(epsg[i], x0, y0, produit, annee)
            print(f"  {produit}{annee} :", {k: round(v, 2) for k, v in parts.items() if v > 0})
