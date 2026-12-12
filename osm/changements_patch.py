"""
Le quartier d'un patch So2Sat a-t-il changé depuis l'image (vers 2017) ? Et si oui, quelles sources
de bâtiments datent d'AVANT le changement ?

  1. series_ville()          : séries annuelles de trois détecteurs, pour tous les patches d'une ville
                               (une requête Earth Engine par ville, par année et par détecteur)
  2. signaux()               : de chaque série, un « signal de changement » par année (gain de bâti)
  3. seuils_bruit()          : le bruit de chaque détecteur, estimé sur le train lui-même, par climat et par année
  4. detecter_changement()   : année du changement (signal au-dessus du seuil deux années de suite), par détecteur
  5. combiner_detecteurs()   : décision par patch, et accord entre détecteurs
  6. sources_valides()       : les sources dont les données datent d'avant le changement

Les trois détecteurs, tous à 10 m ou plus fin, tous dans Earth Engine :
  - "DW"   : Dynamic World, classe dominante de l'année (voir demo_dynamicworld_patch.py), 2016-2025.
             Saturé en ville dense (100 % bâti chaque année) ; confond bâti et sol nu dans le désert.
  - "Esri" : Esri / Impact Observatory, carte annuelle 2017-2024 (voir demo_worldcover_patch.py).
             Un deuxième avis d'occupation du sol, indépendant de Dynamic World.
  - "OB"   : Open Buildings 2.5D Temporal, 2016-2023 : surface bâtie et nombre de bâtiments.
             Le seul qui voit une DENSIFICATION en ville dense ; ne couvre pas l'Europe ni l'Amérique du Nord.

Règles tirées de l'analyse de comparaison_sources_patches_so2sat.ipynb (section 9) :
  - on ne compte que les GAINS de bâti pour DW et Esri (leurs pertes sont surtout des faux signaux :
    ombres des tours, sol nu du désert) ;
  - les pertes ne sont comptées qu'avec Open Buildings, et jamais en climat aride ;
  - un changement doit DURER (deux années de suite au-dessus du seuil), pour écarter le bruit d'une année.

Les grilles sont celles des patches So2Sat, dans leur projection UTM (coin nord-ouest x0, y0).

Dépendances : pip install earthengine-api numpy pandas
"""
import hashlib
import pickle
import time
from pathlib import Path

import ee
import numpy as np
import pandas as pd

from connexion_ee import initialiser_ee

COTE_M = 320
ANNEE_SO2SAT = 2017                 # année supposée des images So2Sat
DOSSIER_CACHE = Path(__file__).parent / "cache" / "changements"

DETECTEURS = ["DW", "Esri", "OB"]
ANNEES = {"DW": list(range(2016, 2026)), "Esri": list(range(2017, 2025)), "OB": list(range(2016, 2024))}
# Référence « état de l'image So2Sat » : mode de 2016-2017 pour DW, carte 2017 pour Esri, moyenne 2016-2017 pour OB
ANNEES_REFERENCE = {"DW": (2016, 2017), "Esri": (2017,), "OB": (2016, 2017)}

DW_COLLECTION = "GOOGLE/DYNAMICWORLD/V1"
DW_BATI = 6
ESRI_COLLECTION = "projects/sat-io/open-datasets/landcover/ESRI_Global-LULC_10m_TS"
ESRI_BATI = 7
OB_COLLECTION = "GOOGLE/Research/open-buildings-temporal/v1"
OB_SEUIL_PRESENCE = 0.5

# Seuils de détection (réglés sur le train, voir le notebook changements_quartiers_so2sat.ipynb)
K_MAD = 4                           # signal > médiane + K_MAD x MAD des patches du même climat la même année
PLANCHER_PTS = {"DW": 8.0, "Esri": 8.0, "OB": 4.0}   # et au moins ce nombre de points de % au-dessus de la médiane
DUREE_MIN_ANS = 2                   # le signal doit rester au-dessus du seuil deux années de suite
CLIMATS_SANS_PERTE = {"aride"}      # pas de détection de pertes de bâti dans ces climats

# Année des données de chaque source de bâtiments. Approximative :
#   - EUBUCCO v0.2 (2023) reprend des cadastres et OSM de dates variées, souvent antérieures ;
#   - OSM : extrait du jour de la requête (2025), mais beaucoup de bâtiments sont saisis depuis longtemps ;
#   - GBA : images PlanetScope de 2019 ;
#   - Microsoft : images de 2014 à 2023 selon les régions ; 2021 en moyenne ;
#   - Open Buildings Temporal : on choisit l'année (ANNEE_OB = 2017 dans les notebooks).
DATES_SOURCES = {"EUBUCCO": 2023, "OSM": 2025, "GBA": 2019, "Microsoft": 2021, "OpenBuildings": 2017,
                 "GloBFP3D": 2020, "GHS_OBAT": 2020}     # ces deux-là : hauteurs seulement (dernier recours)
MARGE_ANS = 1                       # une source est valide si son année < année du changement - MARGE_ANS


# ---------------------------------------------------------------- 1. séries annuelles par ville

def _carres(patches, epsg):
    """FeatureCollection des carrés de 320 m (propriété « ligne »), dans la projection UTM `epsg`."""
    proj = ee.Projection(f"EPSG:{int(epsg)}")
    return ee.FeatureCollection([
        ee.Feature(ee.Geometry.Rectangle([float(x0), float(y0) - COTE_M, float(x0) + COTE_M, float(y0)], proj, False),
                   {"ligne": int(ligne)})
        for ligne, x0, y0 in zip(patches["ligne"], patches["x0"], patches["y0"])])


def _reduire(image, carres, epsg, echelle, reducteur):
    """reduceRegions sur les carrés, avec trois essais (Earth Engine renvoie parfois des erreurs passagères)."""
    for essai in range(3):
        try:
            fc = image.reduceRegions(collection=carres, reducer=reducteur, scale=echelle, crs=f"EPSG:{int(epsg)}")
            return {f["properties"]["ligne"]: f["properties"] for f in fc.getInfo()["features"]}
        except ee.EEException:
            if essai == 2:
                raise
            time.sleep(5 * (essai + 1))


def _mode_dw(zone, annees):
    debut, fin = min(annees), max(annees)
    return (ee.ImageCollection(DW_COLLECTION).filterBounds(zone)
            .filterDate(f"{debut}-01-01", f"{fin + 1}-01-01").select("label").reduce(ee.Reducer.mode()))


def _proba_dw(zone, annee):
    return (ee.ImageCollection(DW_COLLECTION).filterBounds(zone)
            .filterDate(f"{annee}-01-01", f"{annee + 1}-01-01").select("built").median())


def _esri(annee):
    return ee.ImageCollection(ESRI_COLLECTION).filterDate(f"{annee}-01-01", f"{annee + 1}-01-01").mosaic().select("b1")


def _ob(annee):
    return (ee.ImageCollection(OB_COLLECTION).filter(ee.Filter.calendarRange(annee, annee, "year")).mosaic())


def _bandes_classes(classe, reference, code_bati):
    """Parts (0-1) : bâti, gain (non bâti dans la référence -> bâti), perte, et tout changement de classe."""
    bati, bati_ref = classe.eq(code_bati), reference.eq(code_bati)
    return ee.Image.cat([bati.rename("bati"),
                         bati_ref.Not().And(bati).rename("gain"),
                         bati_ref.And(bati.Not()).rename("perte"),
                         classe.neq(reference).rename("change")])


def _une_annee(detecteur, annee, carres, zone, epsg):
    """{ligne: {variable: valeur}} pour un détecteur et une année. Parts en %, nombres de bâtiments bruts."""
    if detecteur == "DW":
        image = _bandes_classes(_mode_dw(zone, [annee]), _mode_dw(zone, ANNEES_REFERENCE["DW"]), DW_BATI)
        image = image.addBands(_proba_dw(zone, annee).rename("proba"))
        res = _reduire(image, carres, epsg, 10, ee.Reducer.mean())
        return {l: {k: (100 * v[k] if v.get(k) is not None and k != "proba" else v.get(k))
                    for k in ("bati", "gain", "perte", "change", "proba")} for l, v in res.items()}
    if detecteur == "Esri":
        image = _bandes_classes(_esri(annee), _esri(ANNEES_REFERENCE["Esri"][0]), ESRI_BATI)
        res = _reduire(image, carres, epsg, 10, ee.Reducer.mean())
        return {l: {k: (100 * v[k] if v.get(k) is not None else None) for k in ("bati", "gain", "perte", "change")}
                for l, v in res.items()}
    if detecteur == "OB":
        image = _ob(annee)
        bati = image.select("building_presence").gt(OB_SEUIL_PRESENCE)
        parts = _reduire(ee.Image.cat([bati.rename("bati"),
                                       image.select("building_height").updateMask(bati).rename("hauteur")]),
                         carres, epsg, 1, ee.Reducer.mean())
        # Nombre de bâtiments : somme des fractions à la résolution native de 0,5 m
        # (avec une seule bande, Earth Engine nomme la sortie d'après le réducteur : on la renomme « nb »)
        nombres = _reduire(image.select("building_fractional_count"), carres, epsg, 0.5,
                           ee.Reducer.sum().setOutputs(["nb"]))
        return {l: {"bati": 100 * v["bati"] if v.get("bati") is not None else None,
                    "hauteur": v.get("hauteur"),
                    "nb": nombres.get(l, {}).get("nb") if v.get("bati") is not None else None}
                for l, v in parts.items()}
    raise ValueError(f"détecteur inconnu : {detecteur}")


def _couvre_ob(zone):
    return ee.ImageCollection(OB_COLLECTION).filterBounds(zone).size().getInfo() > 0


def series_ville(patches, detecteur, split="training", afficher=False):
    """Étape 1 : séries annuelles d'un détecteur pour les patches d'UNE ville (même projection UTM).

    patches : DataFrame avec ligne, epsg, x0, y0 (coin nord-ouest, false northing corrigé).
    Renvoie un DataFrame long : ligne, detecteur, annee, et les variables du détecteur.
    Le résultat de chaque (ville, détecteur, année) est gardé dans cache/changements/.
    """
    initialiser_ee()
    DOSSIER_CACHE.mkdir(parents=True, exist_ok=True)
    lignes_tri = sorted(int(l) for l in patches["ligne"])
    empreinte = hashlib.md5(",".join(map(str, lignes_tri)).encode()).hexdigest()[:10]
    lignes = []
    for epsg, groupe in patches.groupby("epsg"):        # une ville peut chevaucher deux zones UTM
        carres = _carres(groupe, epsg)
        zone = carres.geometry().bounds(1, ee.Projection("EPSG:4326"))
        couvert = detecteur != "OB" or _couvre_ob(zone)
        for annee in ANNEES[detecteur]:
            fichier = DOSSIER_CACHE / f"{split}_{int(epsg)}_{empreinte}_{detecteur}{annee}.pkl"
            if fichier.exists():
                res = pickle.loads(fichier.read_bytes())
            else:
                res = _une_annee(detecteur, annee, carres, zone, epsg) if couvert else {}
                fichier.write_bytes(pickle.dumps(res))
                if afficher:
                    print(f"    {detecteur} {annee} EPSG:{epsg} : {len(res)} patches")
            for l in groupe["ligne"]:
                lignes.append({"ligne": int(l), "detecteur": detecteur, "annee": annee, **res.get(int(l), {})})
    return pd.DataFrame(lignes)


# ---------------------------------------------------------------- 2. signaux de changement

def signaux(series):
    """Étape 2 : un signal de gain (et de perte) par patch, détecteur et année, en points de %.

    DW, Esri : part des pixels passés de non bâti (référence) à bâti ; perte = l'inverse (non utilisée).
    OB       : écart de surface bâtie à la moyenne de référence (2016-2017) ; perte = écart négatif.
    Renvoie un DataFrame long : ligne, detecteur, annee, gain, perte.
    """
    sortie = []
    for detecteur, s in series.groupby("detecteur"):
        s = s.copy()
        if detecteur in ("DW", "Esri"):
            s["signal_gain"], s["signal_perte"] = s["gain"], s["perte"]
        else:
            ref = (s[s["annee"].isin(ANNEES_REFERENCE["OB"])].groupby("ligne")["bati"].mean())
            ecart = s["bati"] - s["ligne"].map(ref)
            s["signal_gain"], s["signal_perte"] = ecart, -ecart
        sortie.append(s[["ligne", "detecteur", "annee", "signal_gain", "signal_perte"]])
    return pd.concat(sortie, ignore_index=True)


# ---------------------------------------------------------------- 3. bruit

def seuils_bruit(sig, climats, k=K_MAD, plancher=PLANCHER_PTS):
    """Étape 3 : seuil de détection par détecteur, climat, année et sens (gain ou perte).

    La plupart des quartiers ne changent pas : la distribution du signal sur tous les patches d'un même climat,
    une année donnée, mesure le bruit du détecteur (ombres, nuages, désert, dérive du modèle). Seuil =
    médiane + max(k x MAD, plancher). Le MAD est mis à l'échelle d'un écart-type (x 1,4826).
    climats : Series ligne -> groupe climatique.
    """
    d = sig.assign(climat=sig["ligne"].map(climats))
    lignes = []
    for (detecteur, climat, annee), g in d.groupby(["detecteur", "climat", "annee"]):
        for sens in ("gain", "perte"):
            v = g[f"signal_{sens}"].dropna()
            if len(v) < 10:
                continue
            med = float(v.median())
            mad = 1.4826 * float((v - med).abs().median())
            lignes.append({"detecteur": detecteur, "climat": climat, "annee": annee, "sens": sens,
                           "n": len(v), "mediane": med, "mad": mad,
                           "seuil": med + max(k * mad, plancher[detecteur])})
    return pd.DataFrame(lignes)


# ---------------------------------------------------------------- 4. détection par détecteur

def detecter_changement(sig, seuils, climats, duree=DUREE_MIN_ANS):
    """Étape 4 : pour chaque patch et détecteur, la première année où le signal dépasse le seuil
    `duree` années de suite (la dernière année de la série compte si elle dépasse seule : on ne peut
    pas encore savoir si elle dure, on la marque « fin_de_serie »).

    Gains : DW, Esri, OB. Pertes : OB seulement, et pas dans CLIMATS_SANS_PERTE.
    Renvoie une ligne par (patch, détecteur) : disponible, change, sens, annee_changement, ampleur_pts.
    """
    d = sig.assign(climat=sig["ligne"].map(climats))
    s = seuils.pivot_table(index=["detecteur", "climat", "annee"], columns="sens", values="seuil")
    d = d.join(s, on=["detecteur", "climat", "annee"])
    resultats = []
    for (ligne, detecteur), g in d.sort_values("annee").groupby(["ligne", "detecteur"]):
        climat = g["climat"].iloc[0]
        dispo = g["signal_gain"].notna()
        ligne_res = {"ligne": ligne, "detecteur": detecteur, "disponible": bool(dispo.sum() >= 3),
                     "change": False, "sens": None, "annee_changement": np.nan, "ampleur_pts": np.nan,
                     "fin_de_serie": False}
        sens_possibles = ["gain"] + (["perte"] if detecteur == "OB" and climat not in CLIMATS_SANS_PERTE else [])
        candidats = []
        for sens in sens_possibles:
            if sens not in g:
                continue
            au_dessus = (g[f"signal_{sens}"] > g[sens]).to_numpy()
            annees = g["annee"].to_numpy()
            for i in range(len(au_dessus)):
                fenetre = au_dessus[i:i + duree]
                if annees[i] <= ANNEE_SO2SAT:
                    continue                      # la référence elle-même
                if fenetre.all() and (len(fenetre) == duree or i == len(au_dessus) - 1):
                    ampleur = float(np.nanmax(g[f"signal_{sens}"].to_numpy()[i:]))
                    candidats.append((int(annees[i]), sens, ampleur, len(fenetre) < duree))
                    break
        if candidats:
            annee, sens, ampleur, fin = min(candidats)
            ligne_res.update(change=True, sens=sens, annee_changement=annee, ampleur_pts=round(ampleur, 1),
                             fin_de_serie=fin)
        resultats.append(ligne_res)
    return pd.DataFrame(resultats)


# ---------------------------------------------------------------- 5. décision par patch

def combiner_detecteurs(detection, accord_min=2):
    """Étape 5 : une ligne par patch.

    change : au moins `accord_min` détecteurs disponibles le signalent ; s'il n'y a qu'un détecteur
             disponible, il suffit (cas rare). annee_changement : la plus précoce des détecteurs qui
             le signalent (choix prudent pour juger la date des sources).
    change_un_detecteur : au moins un détecteur le signale (version permissive, pour comparaison).
    """
    lignes = []
    for ligne, g in detection.groupby("ligne"):
        dispo = g[g["disponible"]]
        signalent = dispo[dispo["change"]]
        besoin = min(accord_min, max(len(dispo), 1))
        r = {"ligne": ligne, "nb_detecteurs": len(dispo), "nb_signalent": len(signalent),
             "detecteurs_signalent": "+".join(sorted(signalent["detecteur"])),
             "change_un_detecteur": len(signalent) >= 1,
             "change": len(signalent) >= besoin and len(dispo) > 0,
             "annee_changement": signalent["annee_changement"].min() if len(signalent) else np.nan}
        for d in DETECTEURS:
            x = g[g["detecteur"] == d]
            r[f"{d}_change"] = bool(x["change"].iloc[0]) if len(x) and x["disponible"].iloc[0] else np.nan
            r[f"{d}_annee"] = x["annee_changement"].iloc[0] if len(x) else np.nan
            r[f"{d}_ampleur_pts"] = x["ampleur_pts"].iloc[0] if len(x) else np.nan
        lignes.append(r)
    return pd.DataFrame(lignes)


# ---------------------------------------------------------------- 6. sources valides

def sources_valides(annee_changement, sources=tuple(DATES_SOURCES), marge=MARGE_ANS):
    """Étape 6 : les sources dont les données datent d'avant le changement.

    Pas de changement (NaN) : toutes les sources. Sinon, une source est valide si
    son année < annee_changement - marge (la date d'une source et celle d'un changement sont approximatives).
    """
    if annee_changement is None or pd.isna(annee_changement):
        return list(sources)
    return [s for s in sources if DATES_SOURCES[s] < annee_changement - marge]


if __name__ == "__main__":
    # Test rapide sur trois patches du train, pris dans le cache de l'échantillon (si présent),
    # sinon sur des carrés autour des EXEMPLES de demo_osm_patch.py
    from pyproj import Transformer
    from demo_osm_patch import EXEMPLES

    lignes = []
    for i, (nom, lat, lon) in enumerate(EXEMPLES):
        zone = int(32600 + (lon + 180) // 6 + 1 + (0 if lat >= 0 else 100))
        x, y = Transformer.from_crs(4326, zone, always_xy=True).transform(lon, lat)
        lignes.append({"ligne": -1 - i, "nom": nom, "epsg": zone,
                       "x0": 10 * round((x - COTE_M / 2) / 10), "y0": 10 * round((y + COTE_M / 2) / 10)})
    exemples = pd.DataFrame(lignes)
    for _, p in exemples.iterrows():
        print(f"\n=== {p['nom']} (EPSG:{p['epsg']}) ===")
        for detecteur in DETECTEURS:
            s = series_ville(exemples[exemples["ligne"] == p["ligne"]], detecteur, split="exemples")
            cols = [c for c in ("bati", "gain", "nb") if c in s]
            print(f"  {detecteur:5s}", " ".join(f"{a}:{'/'.join('-' if pd.isna(r[c]) else f'{r[c]:.0f}' for c in cols)}"
                                                for a, r in s.set_index("annee").iterrows()), f"({'/'.join(cols)})")
