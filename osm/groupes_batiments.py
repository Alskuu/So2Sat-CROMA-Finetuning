"""
Groupes de bâtiments contigus d'un patch : la mitoyenneté.

Microsoft dessine un polygone par GROUPE de bâtiments accolés (non séparés par une rue ou un espace libre),
là où EUBUCCO, OSM et GBA dessinent chaque bâtiment. Ce n'est pas une erreur : c'est une autre mesure, et
elle renseigne sur la LCZ (rangées de maisons mitoyennes, îlots d'immeubles accolés, ou bâtiments isolés).

On la calcule ici sur la source d'empreintes retenue du patch, la même pour tous les patches, au lieu de
dépendre de Microsoft. Les bâtiments ne sont PAS fusionnés : on garde leur nombre et leur taille, et on
ajoute des attributs de groupe à côté.

  1. groupes()            : regroupe les bâtiments qui se touchent (à TOLERANCE_M près)
  2. attributs_groupes()  : nombre et taille des groupes, bâtiments par groupe, part mitoyenne
  3. lire_cache()         : bâtiments d'une source, relus du cache du notebook principal et passés en UTM

Format d'un bâtiment : celui de hauteurs_batiments.py (geometrie_utm en mètres, découpée au carré du patch).
Pour Microsoft, chaque polygone est déjà un groupe : les attributs de groupe se lisent directement, et le
nombre de bâtiments n'est pas connu.
"""
import pickle

import numpy as np
import shapely
from shapely.strtree import STRtree

TOLERANCE_M = 1.0       # deux bâtiments à moins de 1 m l'un de l'autre sont accolés (interstices de numérisation)


# ---------------------------------------------------------------- 1. groupes

def groupes(bats, tolerance=TOLERANCE_M):
    """Numéro de groupe de chaque bâtiment (tableau d'entiers, même ordre que `bats`).

    Deux bâtiments sont dans le même groupe s'ils sont reliés par une chaîne de bâtiments distants de moins
    de `tolerance` mètres. Calcul par composantes connexes du graphe « à moins de tolerance de ».
    """
    n = len(bats)
    if n == 0:
        return np.array([], dtype=int)
    geoms = np.array([b["geometrie_utm"] for b in bats], dtype=object)
    arbre = STRtree(geoms)
    gauche, droite = arbre.query(geoms, predicate="dwithin", distance=tolerance)
    # Union-find sur les paires voisines
    parent = np.arange(n)

    def racine(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in zip(gauche, droite):
        if a != b:
            ra, rb = racine(a), racine(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    racines = np.array([racine(i) for i in range(n)])
    _, numeros = np.unique(racines, return_inverse=True)
    return numeros


# ---------------------------------------------------------------- 2. attributs

def attributs_groupes(bats, surface_patch, source=None, tolerance=TOLERANCE_M):
    """Attributs de groupe d'un patch.

    nb_groupes, groupes_par_ha   : groupes de bâtiments contigus touchant le patch
    surface_moy_groupe_m2        : surface bâtie moyenne d'un groupe (dans le patch)
    batiments_par_groupe         : nombre de bâtiments / nombre de groupes (1 = tout est isolé)
    mitoyens_pct                 : part des bâtiments qui touchent au moins un autre bâtiment
    bati_mitoyen_pct             : part de la surface bâtie dans des groupes d'au moins 2 bâtiments
    Pour Microsoft (source == "Microsoft"), chaque polygone est un groupe : le nombre de bâtiments, donc
    batiments_par_groupe et les parts mitoyennes, ne sont pas connus (NaN).
    """
    vide = {"nb_groupes": 0, "groupes_par_ha": 0.0, "surface_moy_groupe_m2": np.nan,
            "batiments_par_groupe": np.nan, "mitoyens_pct": np.nan, "bati_mitoyen_pct": np.nan}
    if not bats:
        return vide
    ha = surface_patch / 10_000
    surfaces = np.array([b["geometrie_utm"].area for b in bats])
    if source == "Microsoft":
        # Les blocs Microsoft peuvent eux-mêmes se toucher : on les regroupe aussi, par cohérence
        num = groupes(bats, tolerance)
        nb = int(num.max()) + 1
        return {**vide, "nb_groupes": nb, "groupes_par_ha": nb / ha,
                "surface_moy_groupe_m2": float(np.bincount(num, surfaces).mean())}
    num = groupes(bats, tolerance)
    nb = int(num.max()) + 1
    taille = np.bincount(num)                       # bâtiments par groupe
    surface_groupe = np.bincount(num, surfaces)
    mitoyen = taille[num] >= 2
    return {"nb_groupes": nb, "groupes_par_ha": nb / ha,
            "surface_moy_groupe_m2": float(surface_groupe.mean()),
            "batiments_par_groupe": len(bats) / nb,
            "mitoyens_pct": 100 * float(mitoyen.mean()),
            "bati_mitoyen_pct": 100 * float(surfaces[mitoyen].sum() / surfaces.sum()) if surfaces.sum() else np.nan}


# ---------------------------------------------------------------- 3. lecture du cache du notebook principal

def _morceaux(geometrie):
    if geometrie.geom_type == "Polygon":
        return [] if geometrie.is_empty else [geometrie]
    return [p for g in getattr(geometrie, "geoms", []) for p in _morceaux(g)]


def lire_cache(dossier, source, epsg, x0, y0, cote_m=320):
    """Bâtiments d'une source relus de cache/patches_so2sat/ (format du notebook principal), en UTM et découpés.

    Renvoie None si la source n'a rien en cache, est hors couverture ou a échoué.
    Même traitement que en_utm() du notebook principal (bâtiment entier ou coupé, morceaux < 1 m² écartés).
    """
    from pyproj import Transformer
    chemin = dossier / f"{epsg}_{round(x0)}_{round(y0)}_{source}.pkl"
    if not chemin.exists():
        return None
    brut = pickle.loads(chemin.read_bytes())
    if brut is None or isinstance(brut, str):
        return None
    vers_utm = Transformer.from_crs(4326, int(epsg), always_xy=True)
    emprise = shapely.box(x0, y0 - cote_m, x0 + cote_m, y0)

    def projeter(c):
        return np.column_stack(vers_utm.transform(c[:, 0], c[:, 1]))

    resultat = []
    for b in brut:
        g = shapely.make_valid(shapely.transform(b["geometrie"], projeter))
        g = shapely.MultiPolygon(_morceaux(g.intersection(emprise)))
        if g.area < 1:
            continue
        entiere = b.get("geometrie_entiere")
        if entiere is not None:
            entiere = shapely.make_valid(shapely.transform(entiere, projeter))
            surface_entiere = entiere.area
            entier = entiere.difference(emprise).area <= 0.01 * max(surface_entiere, 1e-9)
        else:
            surface_entiere, entier = g.area, False
        autres = {k: v for k, v in b.items() if k not in ("geometrie", "geometrie_entiere")}
        resultat.append({**autres, "geometrie_utm": g, "entier": bool(entier), "surface_entiere_m2": surface_entiere})
    return resultat
