"""
Bâtiments 3D-GloBFP sur un patch So2Sat de 320 m (monde entier, année 2020).

  1. emprise()          : d'un point central à un carré de 320 m (repris de demo_osm_patch.py)
  2. tuiles_du_patch()  : dans quelle(s) case(s) de la grille 3D-GloBFP tombe le patch
  3. telecharger()      : télécharge et décompresse une case (figshare), gardée en cache
  4. batiments_3dglobfp() : les bâtiments du carré, avec leur hauteur

Source : Che et al. (2024), « 3D-GloBFP: the first global three-dimensional building footprint
dataset », Earth System Science Data 16, 5357-5374. Données : Zenodo 15487006 (v4), qui renvoie vers
10 dépôts figshare (cases 0 à 2554).

Ce qu'est 3D-GloBFP : les empreintes existantes (Microsoft, OSM, Google-Microsoft (VIDA), EUBUCCO)
avec une hauteur par bâtiment, estimée par XGBoost à partir d'images (Sentinel-1/2, MNS, lumières
nocturnes) et de la forme du bâtiment. C'est donc un MODÈLE, pas une mesure. Les auteurs annoncent
une RMSE de 1,9 à 14,6 m selon la région. Attention : leurs hauteurs de référence incluent des
données publiques (Europe, États-Unis) et Baidu (Chine) ; comparé aux hauteurs gouvernementales
d'EUBUCCO, il peut paraître meilleur qu'il ne l'est ailleurs.

Format : une case = un shapefile (polygones en lon/lat, une colonne Height en mètres).
Les cases pèsent de 30 Mo à 2 Go (compressées) ; chacune est gardée dans osm/cache/3dglobfp/<case>/
avec un index Parquet (voir telecharger()).

Dépendances : pip install duckdb numpy pandas pyarrow shapely
"""
import json
import mmap
import os
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from shapely import wkb
from shapely.geometry import MultiPolygon, Polygon, box

from demo_osm_patch import EXEMPLES, emprise

DOSSIER_CACHE = Path(__file__).resolve().parent / "cache" / "3dglobfp"
GRILLE = DOSSIER_CACHE / "grille" / "world_grid.shp"
URL_GRILLE = "https://zenodo.org/records/15487006/files/world_grid.zip?download=1"
# Les 10 dépôts figshare de la v4 (liste lue dans data_links.txt du dépôt Zenodo)
ARTICLES_FIGSHARE = [28879733, 28881749, 28882700, 28889813, 28890593,
                     28891631, 28903454, 28903853, 28904453, 28906499]


def _connexion():
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")
    return con


def _grille():
    if not GRILLE.exists():
        GRILLE.parent.mkdir(parents=True, exist_ok=True)
        archive = GRILLE.parent / "world_grid.zip"
        urllib.request.urlretrieve(URL_GRILLE, archive)
        zipfile.ZipFile(archive).extractall(GRILLE.parent)
        archive.unlink()
    return GRILLE


def tuiles_du_patch(bbox):
    """Étape 2 : numéros des cases de la grille qui touchent le carré (en général une seule)."""
    s, w, n, e = bbox
    con = _connexion()
    r = con.execute(f"SELECT grid_ID FROM ST_Read('{_grille().as_posix()}') "
                    f"WHERE ST_Intersects(geom, ST_MakeEnvelope({w}, {s}, {e}, {n}))").fetchall()
    return sorted(int(x[0]) for x in r)


@lru_cache(maxsize=1)
def liste_fichiers():
    """Les 2 555 fichiers des dépôts figshare : numéro de case, nom, taille, URL (gardé en cache)."""
    chemin = DOSSIER_CACHE / "fichiers_figshare.csv"
    if chemin.exists():
        return pd.read_csv(chemin)
    lignes = []
    for article in ARTICLES_FIGSHARE:
        page = 1
        while True:
            url = f"https://api.figshare.com/v2/articles/{article}/files?page={page}&page_size=1000"
            fichiers = json.load(urllib.request.urlopen(url, timeout=60))
            if not fichiers:
                break
            lignes += [{"case": int(f["name"].split("_")[0]), "nom": f["name"], "taille_Mo": f["size"] / 1e6,
                        "url": f["download_url"]} for f in fichiers]
            page += 1
    d = pd.DataFrame(lignes)
    DOSSIER_CACHE.mkdir(parents=True, exist_ok=True)
    d.to_csv(chemin, index=False)
    return d


def _lire_dbf_colonne(chemin, nom_colonne):
    """Une colonne numérique d'un .dbf (dBase III), lue d'un bloc avec numpy."""
    with open(chemin, "rb") as f:
        entete = f.read(32)
        n = int.from_bytes(entete[4:8], "little")
        taille_entete = int.from_bytes(entete[8:10], "little")
        taille_ligne = int.from_bytes(entete[10:12], "little")
        position, debut, largeur = 1, None, None       # chaque ligne commence par un octet « supprimé »
        while True:
            champ = f.read(32)
            if champ[0] == 0x0D:
                break
            nom = champ[:11].split(b"\0")[0].decode()
            longueur = champ[16]
            if nom == nom_colonne:
                debut, largeur = position, longueur
            position += longueur
    if debut is None:
        raise KeyError(f"colonne {nom_colonne} absente de {chemin}")
    lignes = np.memmap(chemin, dtype=np.uint8, mode="r", offset=taille_entete, shape=(n, taille_ligne))
    texte = np.asarray(lignes[:, debut:debut + largeur]).copy().view(f"S{largeur}").ravel()
    return pd.to_numeric(pd.Series(texte).str.decode("latin-1").str.strip(), errors="coerce").to_numpy()


def _indexer_shapefile(shp, sortie):
    """Index d'un shapefile de polygones : emprise, hauteur et position de chaque bâtiment dans le .shp.

    Le format shapefile (spécification ESRI de 1998) est simple : le .shx donne la position de chaque
    enregistrement, et chaque polygone commence par son emprise. On le lit directement avec numpy,
    bien plus vite que GDAL sur les grosses cases (6 millions de bâtiments au Caire).
    """
    shx = np.fromfile(shp.with_suffix(".shx"), dtype=">i4", offset=100).reshape(-1, 2)
    positions = shx[:, 0].astype(np.int64) * 2           # en octets (le .shx compte en mots de 16 bits)
    longueurs = shx[:, 1].astype(np.int64) * 2
    donnees = np.memmap(shp, dtype=np.uint8, mode="r")
    # Enregistrement : en-tête de 8 octets, type de forme (4), puis emprise xmin, ymin, xmax, ymax (4 doubles)
    idx = positions[:, None] + 12 + np.arange(32)[None, :]
    emprises = np.asarray(donnees[idx.ravel()]).reshape(-1, 32).copy().view("<f8")
    pd.DataFrame({
        "hauteur": _lire_dbf_colonne(shp.with_suffix(".dbf"), "Height"),
        "xmin": emprises[:, 0], "ymin": emprises[:, 1], "xmax": emprises[:, 2], "ymax": emprises[:, 3],
        "position": positions, "longueur": longueurs,
    }).to_parquet(sortie, row_group_size=50000)


def _polygone(donnees, position):
    """Un enregistrement Polygon du .shp vers un polygone shapely (anneaux horaires = extérieurs)."""
    debut = int(position) + 8
    # int() : sinon numpy calcule les positions en 32 bits et déborde au-delà de 2 Go (case d'Amsterdam : 3,5 Go)
    n_parties, n_points = (int(v) for v in np.frombuffer(donnees[debut + 36:debut + 44], dtype="<i4"))
    parties = np.frombuffer(donnees[debut + 44:debut + 44 + 4 * n_parties], dtype="<i4")
    xy = np.frombuffer(donnees[debut + 44 + 4 * n_parties:debut + 44 + 4 * n_parties + 16 * n_points],
                       dtype="<f8").reshape(-1, 2)
    bornes = list(parties) + [n_points]
    polygones = []
    for a, b in zip(bornes[:-1], bornes[1:]):
        anneau = xy[a:b]
        if len(anneau) < 4:
            continue
        aire = np.sum(anneau[:-1, 0] * anneau[1:, 1] - anneau[1:, 0] * anneau[:-1, 1])
        if aire <= 0 or not polygones:               # sens horaire : un nouvel extérieur
            polygones.append([anneau, []])
        else:                                        # sens antihoraire : un trou du dernier extérieur
            polygones[-1][1].append(anneau)
    morceaux = [Polygon(ext, trous) for ext, trous in polygones]
    return morceaux[0] if len(morceaux) == 1 else MultiPolygon(morceaux)


def telecharger(case):
    """Étape 3 : la case, téléchargée, décompressée et indexée si elle n'est pas en cache.

    Deux formats en cache :
      <case>.parquet        : géométries en WKB (premières cases converties avec DuckDB) ;
      <case>.index.parquet  : emprise, hauteur et position de chaque bâtiment, géométries lues
                              à la demande dans <case>/*.shp (format retenu : plus rapide à créer).
    Renvoie le chemin du Parquet.
    """
    for parquet in (DOSSIER_CACHE / f"{case}.parquet", DOSSIER_CACHE / f"{case}.index.parquet"):
        if parquet.exists():
            return parquet
    dossier = DOSSIER_CACHE / str(case)
    shp = sorted(dossier.glob("**/*.shp")) if dossier.exists() else []
    if not shp:
        ligne = liste_fichiers().set_index("case").loc[case]
        archive = DOSSIER_CACHE / ligne["nom"]
        partiel = archive.with_suffix(".partiel")
        urllib.request.urlretrieve(ligne["url"], partiel)
        os.replace(partiel, archive)
        zipfile.ZipFile(archive).extractall(dossier)
        archive.unlink()
        shp = sorted(dossier.glob("**/*.shp"))
    parquet = DOSSIER_CACHE / f"{case}.index.parquet"
    temporaire = DOSSIER_CACHE / f"{case}.index.partiel"
    _indexer_shapefile(shp[0], temporaire)
    os.replace(temporaire, parquet)
    return parquet


def batiments_3dglobfp(bbox, con=None):
    """Étape 4 : les bâtiments 3D-GloBFP qui touchent le carré.

    Chaque bâtiment est un dictionnaire, au même format que demo_gba_patch.batiments_gba() :
      geometrie          : polygone shapely en lon/lat, découpé au carré du patch
      geometrie_entiere  : le polygone non découpé (pour savoir si le bâtiment est entier)
      hauteur_m          : hauteur estimée (m), None si absente ou nulle
    """
    s, w, n, e = bbox
    con = con or duckdb.connect()
    carre = box(w, s, e, n)
    filtre = f"WHERE xmax >= {w} AND xmin <= {e} AND ymax >= {s} AND ymin <= {n}"
    batiments = []
    for case in tuiles_du_patch(bbox):
        parquet = telecharger(case)
        if parquet.name.endswith(".index.parquet"):
            lignes = con.execute(f"SELECT hauteur, position FROM '{parquet.as_posix()}' {filtre}").fetchall()
            shp = sorted((DOSSIER_CACHE / str(case)).glob("**/*.shp"))[0]
            with open(shp, "rb") as f:
                contenu = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                objets = [(h, _polygone(contenu, p)) for h, p in lignes]
                contenu.close()
        else:
            lignes = con.execute(f"SELECT hauteur, wkb FROM '{parquet.as_posix()}' {filtre}").fetchall()
            objets = [(h, wkb.loads(bytes(g))) for h, g in lignes]
        for hauteur, polygone in objets:
            if not polygone.is_valid:
                polygone = polygone.buffer(0)
            if not polygone.intersects(carre):
                continue
            batiments.append({
                "geometrie": polygone.intersection(carre),
                "geometrie_entiere": polygone,
                "hauteur_m": float(hauteur) if hauteur is not None and hauteur > 0 else None,
            })
    return batiments


if __name__ == "__main__":
    for nom, lat, lon in EXEMPLES:
        bbox = emprise(lat, lon)
        cases = tuiles_du_patch(bbox)
        print(f"{nom} : case(s) {cases}")
        bats = batiments_3dglobfp(bbox)
        hauteurs = sorted(b["hauteur_m"] for b in bats if b["hauteur_m"])
        print(f"  {len(bats)} bâtiments, hauteur médiane {hauteurs[len(hauteurs) // 2] if hauteurs else None}")
