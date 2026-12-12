"""
Choix de la source d'empreintes d'un patch, et hauteur retenue pour chacun de ses bâtiments.

Règle du projet : on ne fusionne JAMAIS les polygones de plusieurs sources. Le nombre de bâtiments,
leur taille moyenne et sa dispersion renseignent sur la LCZ (bâti compact ou ouvert, grands bâtiments
bas...) : fusionner des empreintes, ou boucher les trous d'une source avec une autre, détruirait cette
information. On garde donc, pour chaque patch, UNE source d'empreintes (la plus fine disponible),
et on ne combine que les HAUTEURS des autres sources, lues sous ces empreintes.

  1. indicateurs_source()          : nombre, taille, surface bâtie et hauteurs d'une source sur un patch
  2. choisir_source_empreintes()   : EUBUCCO > OSM (s'il est complet) > GBA > Microsoft (dernier recours)
  3. hauteurs_sous_empreintes()    : pour chaque bâtiment de référence, la hauteur donnée par chaque source
  4. erreurs() / calibrer()        : justesse de chaque source face à une hauteur de référence
  5. Poids, combiner()             : moyenne pondérée par 1/MAE², sans valeurs aberrantes
  6. hauteur_retenue()             : hiérarchie mesurée > OSM mesurée > combinaison > EUBUCCO estimée
  7. evaluer_en_laissant_de_cote() : la combinaison se transpose-t-elle à une ville ou un climat non vus ?
  8. attributs_patch()             : la ligne finale du patch, pour la génération de texte

Format d'un bâtiment (une source sur un patch, en UTM, découpé au carré exact du patch) :
  geometrie_utm       : MultiPolygon shapely en mètres
  hauteur_m           : float ou None
  entier              : True si le bâtiment est entièrement dans le patch
  surface_entiere_m2  : surface du bâtiment non découpé
  + selon la source : origine_hauteur (OSM : "height" ou "levels" ; EUBUCCO : height_source),
    hauteur_ic (EUBUCCO), origine_geometrie (EUBUCCO), origine (GBA)
"""
import numpy as np
import pandas as pd
import shapely
from shapely.strtree import STRtree

CLASSES_HAUTEUR = ["bas", "moyen", "haut"]
SEUILS_M = [10, 25]                 # seuils LCZ de Stewart et Oke : bas < 10 m, moyen 10-25 m, haut > 25 m
HAUTEUR_PLAUSIBLE_M = (2, 300)      # au-delà : valeur aberrante, écartée avant la combinaison
K_MAD = 3                           # écart à la médiane au-delà duquel une hauteur est écartée (en MAD)
MAD_MIN_M = 1.0                     # plancher du MAD : évite d'écarter des valeurs à 1 m près
RECOUVREMENT_MIN = 0.5              # une source « voit » un bâtiment si elle en couvre au moins 50 %
SEUIL_PRESENCE_OB = 0.5             # pixel Open Buildings compté bâti au-delà de cette confiance
N_MIN_CALIBRATION = 30              # bâtiments de référence nécessaires pour calibrer une source dans un groupe
MAE_PAR_DEFAUT_M = 10.0             # MAE supposée d'une source jamais calibrée (poids faible)
COMPLETUDE_MIN = 0.8                # OSM est « complet » si sa surface bâtie atteint 80 % de celle des autres

# Sources de hauteur. On sépare ce qui a une valeur de vérité différente :
#   EUBUCCO_gouv    : hauteur d'un cadastre ou d'un relevé gouvernemental (LiDAR, 3D) -> vérité terrain
#   EUBUCCO_gouv_etages : nombre d'étages officiel x 3 m (ex : cadastre espagnol, qui n'a pas de hauteur)
#   EUBUCCO_estimee : hauteur prédite par le modèle d'EUBUCCO -> une estimation parmi d'autres
#   OSM_mesure      : tag height saisi par un contributeur -> vérité plus faible hors d'Europe
#   (building:levels d'OSM n'est PAS utilisé : test sur le train, 1 654 bâtiments en laissant une ville de côté :
#    MAE 3,63 m avec ou sans, classe correcte 77,8 % avec contre 78,1 % sans ; tag rare hors d'Europe, 0 % au Caire.)
#   GloBFP3D        : 3D-GloBFP (Che et al. 2024), hauteur par empreinte prédite par XGBoost -> un modèle
#   GHS_OBAT        : GHS-OBAT (JRC, 2025), hauteur de la maille de 100 m de GHS-BUILT-H, en POINTS
#                     (centroïdes Overture) -> une hauteur de quartier plutôt que de bâtiment
# Ces deux dernières ne servent qu'aux hauteurs : leurs empreintes ne sont pas candidates (règle « une source
# d'empreintes par patch » inchangée).
# (EUBUCCO reprend parfois les hauteurs d'OSM ou de Microsoft : on les ignore, pour ne pas compter deux fois.)
PREDICTEURS = ["EUBUCCO_gouv_etages", "OSM_mesure", "GBA", "Microsoft", "OpenBuildings",
               "GloBFP3D", "GHS_OBAT"]
NOMS_HAUTEUR = ["EUBUCCO_gouv", "EUBUCCO_estimee"] + PREDICTEURS
HAUTEUR_PAR_ETAGE_M = 3             # testé sur le train : 3,5 m (rapport médian hauteur / étages) centre mieux l'erreur
                                    # (biais -0,3 contre -1,8 m) mais fait tomber la classe correcte de 79 à 61 % (302 bât.)
SOURCES_EN_POINTS = {"GHS_OBAT"}
# Sources gardées hors de la moyenne pondérée, utilisées seulement quand aucune autre ne donne de hauteur.
# Décision prise sur le train (ablation en laissant une ville de côté, 2 588 bâtiments) : les inclure dans la
# moyenne fait passer la MAE de 4,38 à 4,59 m et la classe correcte de 80 à 74 % (de 90 à 38 % en tropical) ;
# calibrées surtout en Europe, où elles sont bonnes, elles se transposent mal aux autres climats.
SOURCES_DERNIER_RECOURS = ("GloBFP3D", "GHS_OBAT")


def classe_hauteur(h):
    if h is None or pd.isna(h):
        return None
    return "bas" if h < SEUILS_M[0] else "moyen" if h < SEUILS_M[1] else "haut"


def mediane_ponderee(valeurs, poids):
    valeurs, poids = np.asarray(valeurs, float), np.asarray(poids, float)
    ordre = np.argsort(valeurs)
    valeurs, cumul = valeurs[ordre], np.cumsum(poids[ordre])
    return float(valeurs[np.searchsorted(cumul, cumul[-1] / 2)])


# ---------------------------------------------------------------- 1. indicateurs d'une source

def indicateurs_source(bats, surface_patch):
    """Indicateurs d'une source sur un patch. {} si la source a échoué ou ne couvre pas le patch.

    Le nombre de bâtiments compte tous ceux qui touchent le patch ; la taille moyenne et sa
    dispersion ne portent que sur les bâtiments ENTIERS (un bâtiment coupé par le bord du patch
    aurait une surface artificiellement petite).
    """
    if bats is None:
        return {}
    surfaces = np.array([b["geometrie_utm"].area for b in bats])
    union = shapely.union_all([b["geometrie_utm"] for b in bats]) if bats else shapely.Polygon()
    entiers = np.array([b["surface_entiere_m2"] for b in bats if b["entier"]])
    connus = [(b["hauteur_m"], s) for b, s in zip(bats, surfaces) if b["hauteur_m"] is not None]
    surface_connue = sum(s for _, s in connus)
    r = {
        "nb_batiments": len(bats),
        "nb_entiers": int(sum(b["entier"] for b in bats)),
        "nb_coupes": int(sum(not b["entier"] for b in bats)),
        "batiments_par_ha": len(bats) / (surface_patch / 10_000),
        "bati_pct": 100 * union.area / surface_patch,
        "surface_moy_m2": float(entiers.mean()) if len(entiers) else np.nan,
        "surface_mediane_m2": float(np.median(entiers)) if len(entiers) else np.nan,
        "surface_ecart_type_m2": float(entiers.std(ddof=1)) if len(entiers) > 1 else np.nan,
        "hauteur_connue_pct": 100 * surface_connue / surfaces.sum() if bats else np.nan,
        "hauteur_m": mediane_ponderee(*zip(*connus)) if connus else np.nan,
    }
    r["cv_surface"] = r["surface_ecart_type_m2"] / r["surface_moy_m2"] if len(entiers) > 1 else np.nan
    for classe in CLASSES_HAUTEUR:
        r[f"{classe}_pct"] = (100 * sum(s for h, s in connus if classe_hauteur(h) == classe) / surface_connue
                              if connus else np.nan)
    return r


# ---------------------------------------------------------------- 2. source d'empreintes

def choisir_source_empreintes(indic, bats_eubucco=None):
    """Source d'empreintes du patch, et la raison du choix.

    indic : {source: indicateurs_source(...) ou {} si indisponible}, sources parmi
            EUBUCCO, OSM, GBA, Microsoft, OpenBuildings (pour OpenBuildings : au moins "bati_pct").
    """
    def dispo(source):
        return bool(indic.get(source))

    if dispo("EUBUCCO"):
        origines = pd.Series([b.get("origine_geometrie") for b in bats_eubucco or []], dtype=object)
        part_msft = float((origines == "msft").mean()) if len(origines) else 0.0
        if part_msft < 0.5:
            return "EUBUCCO", "Europe : empreintes EUBUCCO (cadastre ou OSM)"
        raison_eubucco = f"EUBUCCO écarté : {100 * part_msft:.0f} % de ses empreintes viennent de Microsoft ; "
    else:
        raison_eubucco = ""

    autres = [indic[s]["bati_pct"] for s in ("GBA", "Microsoft", "OpenBuildings", "EUBUCCO") if dispo(s)]
    reference = float(np.median(autres)) if autres else np.nan
    if dispo("OSM"):
        osm = indic["OSM"]["bati_pct"]
        if np.isnan(reference) or reference < 1 or osm >= COMPLETUDE_MIN * reference:
            return "OSM", raison_eubucco + f"OSM complet ({osm:.0f} % bâti, autres sources : {reference:.0f} %)"
        raison_osm = f"OSM incomplet ({osm:.0f} % bâti contre {reference:.0f} % pour les autres) ; "
    else:
        raison_osm = "OSM indisponible ; "
    if dispo("GBA"):
        return "GBA", raison_eubucco + raison_osm + "GBA"
    if dispo("Microsoft"):
        return "Microsoft", raison_eubucco + raison_osm + "Microsoft en dernier recours (blocs fusionnés possibles)"
    return None, "aucune source d'empreintes"


# ---------------------------------------------------------------- 3. hauteurs sous les empreintes

def sources_de_hauteur(batiments_patch):
    """Découpe les sources en « sources de hauteur » (voir NOMS_HAUTEUR).

    batiments_patch : {source: liste de bâtiments ou None} pour EUBUCCO, OSM, GBA, Microsoft, GloBFP3D,
                      GHS_OBAT (pour GHS_OBAT, geometrie_utm est un point).
    Renvoie {nom: liste de (géométrie, hauteur)} : seulement les bâtiments dont la hauteur est connue.
    """
    def garder(source, condition):
        bats = batiments_patch.get(source) or []
        return [(b["geometrie_utm"], b["hauteur_m"]) for b in bats if b["hauteur_m"] is not None and condition(b)]

    def origine(b):
        return str(b.get("origine_hauteur") or "")

    etages_gouv = [(b["geometrie_utm"], b["etages"] * HAUTEUR_PAR_ETAGE_M) for b in batiments_patch.get("EUBUCCO") or []
                   if b.get("etages") and str(b.get("origine_etages") or "").startswith("gov")]
    return {
        "EUBUCCO_gouv": garder("EUBUCCO", lambda b: origine(b).startswith("gov")),
        "EUBUCCO_gouv_etages": etages_gouv,
        "EUBUCCO_estimee": garder("EUBUCCO", lambda b: origine(b) == "estimated"),
        "OSM_mesure": garder("OSM", lambda b: origine(b) == "height"),
        "GBA": garder("GBA", lambda b: True),
        "Microsoft": garder("Microsoft", lambda b: True),
        "GloBFP3D": garder("GloBFP3D", lambda b: True),
        "GHS_OBAT": garder("GHS_OBAT", lambda b: True),
    }


def hauteurs_sous_empreintes(reference, batiments_patch, raster_ob=None, patch=None):
    """Une ligne par bâtiment de référence, une colonne de hauteur par source.

    La hauteur d'une source sous un bâtiment est la moyenne des hauteurs de ses polygones,
    pondérée par leur surface d'intersection avec l'empreinte ; elle n'est retenue que si ces
    polygones couvrent au moins RECOUVREMENT_MIN de l'empreinte. Un bloc Microsoft qui englobe
    dix maisons donne ainsi sa hauteur à chacune : on ne touche pas aux empreintes.
    Pour une source en points (GHS_OBAT), la hauteur est la médiane des points tombés dans l'empreinte.

    raster_ob : (presence, hauteur) de demo_openbuildings_temporal_patch.hauteurs_pixels(), aligné sur
    le patch (patch["x0"], patch["y0"] = coin nord-ouest) ; la hauteur est la médiane des pixels bâtis
    de l'empreinte, si au moins RECOUVREMENT_MIN des pixels de l'empreinte sont bâtis.
    """
    sources = sources_de_hauteur(batiments_patch)
    arbres = {nom: (STRtree([g for g, _ in liste]), np.array([h for _, h in liste]))
              for nom, liste in sources.items() if liste}
    if raster_ob is not None:
        presence, hauteur_ob = raster_ob
        n = presence.shape[0]
        taille = 320 / n
        cx = patch["x0"] + taille * (np.arange(n) + 0.5)
        cy = patch["y0"] - taille * (np.arange(n) + 0.5)
        grille_x, grille_y = np.meshgrid(cx, cy)

    lignes = []
    for i, b in enumerate(reference):
        g = b["geometrie_utm"]
        surface = g.area
        ligne = {"id": i, "surface_m2": surface, "entier": b["entier"],
                 "hauteur_ic": b.get("hauteur_ic")}
        for nom in NOMS_HAUTEUR:
            ligne[nom] = np.nan
        for nom, (arbre, hauteurs) in arbres.items():
            if nom in SOURCES_EN_POINTS:
                idx = arbre.query(g, predicate="contains")
                if len(idx):
                    ligne[nom] = float(np.median(hauteurs[idx]))
                continue
            idx = arbre.query(g, predicate="intersects")
            if len(idx) == 0:
                continue
            inter = shapely.area(shapely.intersection(arbre.geometries.take(idx), g))
            if inter.sum() >= RECOUVREMENT_MIN * surface:
                ligne[nom] = float(np.sum(inter * hauteurs[idx]) / inter.sum())
        if raster_ob is not None:
            dedans = shapely.contains_xy(g, grille_x, grille_y)
            if dedans.sum() > 0:
                batis = dedans & (presence > SEUIL_PRESENCE_OB)
                if batis.sum() >= RECOUVREMENT_MIN * dedans.sum():
                    ligne["OpenBuildings"] = float(np.median(hauteur_ob[batis]))
        lignes.append(ligne)
    return pd.DataFrame(lignes, columns=["id", "surface_m2", "entier", "hauteur_ic"] + NOMS_HAUTEUR)


def ajouter_verite(table):
    """Colonnes verite / type_verite : la hauteur de référence d'un bâtiment, quand elle existe.

    - "gouv"        : hauteur gouvernementale d'EUBUCCO (vraie vérité terrain) ;
    - "osm_mesure"  : tag height d'OSM, hors cadastre (vérité plus faible : saisie par un contributeur).
    """
    table = table.copy()
    table["verite"] = table["EUBUCCO_gouv"]
    table["type_verite"] = np.where(table["EUBUCCO_gouv"].notna(), "gouv", None)
    sans = table["verite"].isna() & table["OSM_mesure"].notna()
    table.loc[sans, "verite"] = table.loc[sans, "OSM_mesure"]
    table.loc[sans, "type_verite"] = "osm_mesure"
    return table


# ---------------------------------------------------------------- 4. justesse des sources

def predicteurs_autorises(type_verite):
    """Quand la vérité est le tag height d'OSM, OSM ne peut pas servir à se prédire lui-même."""
    if type_verite == "osm_mesure":
        return [p for p in PREDICTEURS if not p.startswith("OSM")]
    return PREDICTEURS


def erreurs(table):
    """Format long : une ligne par (bâtiment avec vérité, source qui donne une hauteur)."""
    lignes = []
    for r in table[table["verite"].notna()].itertuples():
        for source in predicteurs_autorises(r.type_verite):
            h = getattr(r, source)
            if not pd.isna(h):
                lignes.append({"ville": r.ville, "climat": r.climat, "ligne_patch": r.ligne_patch,
                               "type_verite": r.type_verite, "source": source, "surface_m2": r.surface_m2,
                               "verite": r.verite, "hauteur": h, "erreur": h - r.verite,
                               "classe_ok": classe_hauteur(h) == classe_hauteur(r.verite)})
    return pd.DataFrame(lignes)


def calibrer(err, par=()):
    """MAE, biais, erreur médiane, exactitude de classe, par source (et par groupe si demandé)."""
    if err.empty:
        return pd.DataFrame()
    return (err.groupby(list(par) + ["source"])
            .agg(n=("erreur", "size"),
                 mae_m=("erreur", lambda e: e.abs().mean()),
                 biais_m=("erreur", "mean"),
                 erreur_mediane_m=("erreur", lambda e: e.abs().median()),
                 classe_ok_pct=("classe_ok", lambda c: 100 * c.mean()))
            .reset_index())


class Poids:
    """Poids 1/MAE² de chaque source, du plus local au plus général : ville, puis climat, puis tout le train.

    Un niveau n'est utilisé que s'il a au moins N_MIN_CALIBRATION bâtiments de référence pour la source.
    """

    def __init__(self, err):
        self.niveaux = []
        for par in (("ville",), ("climat",), ()):
            cal = calibrer(err, par)
            table = {}
            for r in cal.itertuples():
                if r.n >= N_MIN_CALIBRATION:
                    cle = tuple(getattr(r, p) for p in par) + (r.source,)
                    table[cle] = r.mae_m
            self.niveaux.append((par, table))

    def mae(self, source, ville, climat):
        valeurs = {"ville": ville, "climat": climat}
        for par, table in self.niveaux:
            cle = tuple(valeurs[p] for p in par) + (source,)
            if cle in table:
                return table[cle], (par[0] if par else "global")
        return MAE_PAR_DEFAUT_M, "défaut"

    def __call__(self, source, ville, climat):
        mae, _ = self.mae(source, ville, climat)
        return 1 / max(mae, 0.5) ** 2


# ---------------------------------------------------------------- 5-6. combinaison et hauteur retenue

def combiner(valeurs, poids):
    """Moyenne pondérée robuste. valeurs, poids : {source: float}.

    1. on écarte les hauteurs hors de HAUTEUR_PLAUSIBLE_M ;
    2. avec au moins 3 valeurs, on écarte celles à plus de K_MAD MAD de la médiane ;
    3. moyenne pondérée des restantes ; incertitude = écart-type pondéré (ou, avec une seule
       valeur, l'erreur moyenne de cette source, 1/sqrt(poids)).
    Renvoie (hauteur, incertitude, sources gardées) ; (nan, nan, []) si rien.
    """
    v = {s: h for s, h in valeurs.items()
         if not pd.isna(h) and HAUTEUR_PLAUSIBLE_M[0] <= h <= HAUTEUR_PLAUSIBLE_M[1]}
    if len(v) >= 3:
        med = np.median(list(v.values()))
        mad = max(1.4826 * np.median([abs(h - med) for h in v.values()]), MAD_MIN_M)
        v = {s: h for s, h in v.items() if abs(h - med) <= K_MAD * mad}
    if not v:
        return np.nan, np.nan, []
    w = np.array([poids[s] for s in v])
    h = np.array(list(v.values()))
    moyenne = float(np.sum(w * h) / w.sum())
    incertitude = (float(np.sqrt(np.sum(w * (h - moyenne) ** 2) / w.sum())) if len(v) > 1
                   else float(1 / np.sqrt(w[0])))
    return moyenne, incertitude, sorted(v)


def hauteur_retenue(r, poids, ville, climat, exclure=(), dernier_recours=SOURCES_DERNIER_RECOURS):
    """Hauteur retenue pour un bâtiment (une ligne de hauteurs_sous_empreintes).

    1. hauteur gouvernementale d'EUBUCCO : gardée telle quelle ;
    1 bis. nombre d'étages gouvernemental d'EUBUCCO x 3 m ;
    2. tag height d'OSM : gardé tel quel (mesure saisie par un contributeur) ;
    3. sinon moyenne pondérée robuste des autres sources (GBA, Microsoft, Open Buildings),
       poids 1/MAE² appris sur le train dans la ville, le climat, ou globalement ;
    4. sinon la hauteur estimée par EUBUCCO, s'il y en a une ;
    5. sinon la moyenne pondérée des sources de dernier recours (3D-GloBFP, GHS-OBAT), origine « modele_global ».
    La hauteur EUBUCCO estimée n'entre pas dans la moyenne (elle ne peut pas être calibrée : là où
    EUBUCCO a une hauteur gouvernementale, il n'a pas d'estimation). On signale seulement quand la
    combinaison sort de son intervalle de confiance.
    `exclure` retire des sources (pour l'évaluation en laissant de côté).
    `dernier_recours` : sources gardées hors de la moyenne (étape 5) ; () les remet dans la moyenne (ablation).
    """
    if "EUBUCCO_gouv" not in exclure and not pd.isna(r["EUBUCCO_gouv"]):
        return {"hauteur": r["EUBUCCO_gouv"], "origine": "gouv", "incertitude": 0.0, "nb_sources": 1,
                "sources": "EUBUCCO_gouv", "hors_ic_eubucco": False}
    if "EUBUCCO_gouv_etages" not in exclure and not pd.isna(r["EUBUCCO_gouv_etages"]):
        mae, _ = poids.mae("EUBUCCO_gouv_etages", ville, climat)
        return {"hauteur": r["EUBUCCO_gouv_etages"], "origine": "gouv_etages", "incertitude": mae, "nb_sources": 1,
                "sources": "EUBUCCO_gouv_etages", "hors_ic_eubucco": False}
    if "OSM_mesure" not in exclure and not pd.isna(r["OSM_mesure"]):
        mae, _ = poids.mae("OSM_mesure", ville, climat)
        return {"hauteur": r["OSM_mesure"], "origine": "osm_mesure", "incertitude": mae, "nb_sources": 1,
                "sources": "OSM_mesure", "hors_ic_eubucco": False}
    candidats = [s for s in PREDICTEURS if s not in ("OSM_mesure", "EUBUCCO_gouv_etages") and s not in exclure
                 and s not in dernier_recours]
    valeurs = {s: r[s] for s in candidats}
    w = {s: poids(s, ville, climat) for s in candidats}
    h, incertitude, gardees = combiner(valeurs, w)
    ic = r.get("hauteur_ic")
    ic = ic if isinstance(ic, tuple) else None     # None ou NaN : pas d'intervalle
    if gardees:
        hors_ic = bool(ic) and not (ic[0] <= h <= ic[1])
        return {"hauteur": h, "origine": "combinaison", "incertitude": incertitude, "nb_sources": len(gardees),
                "sources": "+".join(gardees), "hors_ic_eubucco": hors_ic}
    if "EUBUCCO_estimee" not in exclure and not pd.isna(r["EUBUCCO_estimee"]):
        largeur = (ic[1] - ic[0]) / 2 if ic else np.nan
        return {"hauteur": r["EUBUCCO_estimee"], "origine": "eubucco_estimee", "incertitude": largeur,
                "nb_sources": 1, "sources": "EUBUCCO_estimee", "hors_ic_eubucco": False}
    recours = [s for s in dernier_recours if s not in exclure]
    h, incertitude, gardees = combiner({s: r[s] for s in recours}, {s: poids(s, ville, climat) for s in recours})
    if gardees:
        return {"hauteur": h, "origine": "modele_global", "incertitude": incertitude, "nb_sources": len(gardees),
                "sources": "+".join(gardees), "hors_ic_eubucco": False}
    return {"hauteur": np.nan, "origine": "inconnue", "incertitude": np.nan, "nb_sources": 0, "sources": "",
            "hors_ic_eubucco": False}


# ---------------------------------------------------------------- 7. évaluation

def evaluer_en_laissant_de_cote(table, groupe, sans=(), dernier_recours=SOURCES_DERNIER_RECOURS):
    """Pour chaque valeur g de `groupe` (ville ou climat) qui a des bâtiments avec vérité :
    on calibre les poids SANS g, on prédit la hauteur de ces bâtiments sans utiliser leur vérité,
    puis on compare à la vérité. On compare la combinaison :
      - à chaque source seule, sur les bâtiments qu'elle voit ;
      - à la meilleure source seule, et à la médiane simple des sources, sur les MÊMES bâtiments.
    `sans` : sources retirées partout (combinaison et médiane), pour mesurer ce qu'apporte une source
    (ablation) : on compare l'évaluation avec et sans elle, sur les mêmes bâtiments.
    `dernier_recours` : passé à hauteur_retenue (() = toutes les sources dans la moyenne).
    Renvoie le détail par bâtiment (voir resumer_evaluation pour le résumé).
    """
    resultats = []
    for g in sorted(table.loc[table["verite"].notna(), groupe].unique()):
        apprentissage = table[table[groupe] != g]
        poids = Poids(erreurs(apprentissage))
        evalue = table[(table[groupe] == g) & table["verite"].notna()]
        for r in evalue.to_dict("records"):
            exclure = ("EUBUCCO_gouv", "OSM_mesure", "EUBUCCO_estimee") if r["type_verite"] == "osm_mesure" \
                else ("EUBUCCO_gouv", "EUBUCCO_estimee")
            exclure = exclure + tuple(sans)
            # La vérité gouvernementale est masquée ; le tag height d'OSM, s'il existe, reste une source
            # (il serait disponible en vrai) mais il est alors pris tel quel par la hiérarchie.
            pred = hauteur_retenue(r, poids, r["ville"], r["climat"], exclure=exclure, dernier_recours=dernier_recours)
            autorises = [s for s in predicteurs_autorises(r["type_verite"]) if s not in sans]
            sources_dispo = [s for s in autorises if not pd.isna(r[s])]
            med = (float(np.median([r[s] for s in sources_dispo
                                    if HAUTEUR_PLAUSIBLE_M[0] <= r[s] <= HAUTEUR_PLAUSIBLE_M[1]] or [np.nan]))
                   if sources_dispo else np.nan)
            resultats.append({groupe: g, "type_verite": r["type_verite"], "verite": r["verite"],
                              "surface_m2": r["surface_m2"], "combinaison": pred["hauteur"],
                              "origine": pred["origine"], "mediane_simple": med,
                              **{s: (r[s] if s in autorises else np.nan) for s in PREDICTEURS}})
    detail = pd.DataFrame(resultats)
    return detail


def resumer_evaluation(detail, groupe):
    """MAE de la combinaison, de la médiane simple et de chaque source, par groupe et au total."""
    lignes = []
    for g, d in list(detail.groupby(groupe)) + [("TOUS", detail)]:
        ligne = {groupe: g, "n_batiments": len(d)}
        vus = d[d["combinaison"].notna()]
        ligne["couverture_combinaison_pct"] = 100 * len(vus) / len(d) if len(d) else np.nan
        ligne["mae_combinaison"] = (vus["combinaison"] - vus["verite"]).abs().mean()
        ligne["mae_mediane_simple"] = (vus["mediane_simple"] - vus["verite"]).abs().mean()
        ligne["classe_ok_combinaison_pct"] = 100 * np.mean(
            [classe_hauteur(a) == classe_hauteur(b) for a, b in zip(vus["combinaison"], vus["verite"])]) \
            if len(vus) else np.nan
        for s in PREDICTEURS:
            vs = d[d[s].notna()]
            ligne[f"mae_{s}"] = (vs[s] - vs["verite"]).abs().mean() if len(vs) else np.nan
            ligne[f"n_{s}"] = len(vs)
            # Sur les mêmes bâtiments que la combinaison : la source seule fait-elle mieux ?
            commun = vus[vus[s].notna()]
            ligne[f"mae_combi_sur_{s}"] = (commun["combinaison"] - commun["verite"]).abs().mean() \
                if len(commun) else np.nan
        lignes.append(ligne)
    return pd.DataFrame(lignes)


# ---------------------------------------------------------------- 8. attributs finaux du patch

def attributs_patch(reference, hauteurs, source, surface_patch):
    """La ligne finale d'un patch : empreintes de `source`, hauteurs retenues bâtiment par bâtiment.

    hauteurs : hauteurs_sous_empreintes(...) avec les colonnes de hauteur_retenue() ajoutées.
    """
    ind = indicateurs_source(reference, surface_patch)
    a = {
        "source_empreintes": source,
        "nb_batiments": ind.get("nb_batiments", 0),
        "nb_entiers": ind.get("nb_entiers", 0),
        "nb_coupes": ind.get("nb_coupes", 0),
        "batiments_par_ha": ind.get("batiments_par_ha", 0.0),
        "bati_pct": ind.get("bati_pct", 0.0),
        "surface_moy_m2": ind.get("surface_moy_m2", np.nan),
        "surface_mediane_m2": ind.get("surface_mediane_m2", np.nan),
        "surface_ecart_type_m2": ind.get("surface_ecart_type_m2", np.nan),
        "cv_surface": ind.get("cv_surface", np.nan),
        "blocs_microsoft": source == "Microsoft",
    }
    if source == "Microsoft":
        # Microsoft regroupe les bâtiments mitoyens : le nombre est sous-estimé et la dispersion
        # des tailles n'a pas de sens. On garde la taille moyenne comme approximation.
        a["surface_ecart_type_m2"] = a["cv_surface"] = np.nan
    connus = hauteurs[hauteurs["hauteur"].notna()]
    surface_totale = hauteurs["surface_m2"].sum()
    if len(connus):
        a["hauteur_mediane_m"] = mediane_ponderee(connus["hauteur"], connus["surface_m2"])
        for classe in CLASSES_HAUTEUR:
            a[f"{classe}_pct"] = 100 * connus.loc[connus["hauteur"].map(classe_hauteur) == classe,
                                                  "surface_m2"].sum() / connus["surface_m2"].sum()
        a["incertitude_hauteur_m"] = float(np.average(connus["incertitude"].fillna(MAE_PAR_DEFAUT_M),
                                                      weights=connus["surface_m2"]))
    else:
        a["hauteur_mediane_m"] = a["incertitude_hauteur_m"] = np.nan
        for classe in CLASSES_HAUTEUR:
            a[f"{classe}_pct"] = np.nan
    a["hauteur_connue_pct"] = 100 * connus["surface_m2"].sum() / surface_totale if surface_totale else np.nan
    mesurees = hauteurs["origine"].isin(["gouv", "gouv_etages", "osm_mesure"])
    a["hauteur_mesuree_pct"] = (100 * hauteurs.loc[mesurees, "surface_m2"].sum() / surface_totale
                                if surface_totale else np.nan)
    return a
