"""
Bâtiments GHS-OBAT (JRC, Commission européenne) sur un patch So2Sat de 320 m (monde entier, année 2020).

  1. emprise()         : d'un point central à un carré de 320 m (repris de demo_osm_patch.py)
  2. PAYS_VILLES       : le code pays ISO 3166-1 alpha-3 de chaque ville So2Sat (une collection par pays)
  3. batiments_ghsobat() : requête Earth Engine, on ne récupère que les bâtiments du carré

Source : Florio et al. (2025), « GHS-OBAT: Global, Open Building Attribute data reporting age,
function, height and compactness at footprint level », Data in Brief, 111751.
doi:10.2905/f41a22f1-5741-4c41-86eb-6384654f6927 (licence CC BY 4.0).
Catalogue Earth Engine : https://gee-community-catalog.org/projects/ghs_obat/

Ce qu'est GHS-OBAT : les 2,3 milliards d'empreintes d'Overture Maps, chacune avec des attributs
tirés des grilles GHSL (année de référence 2020) :
  - height      : hauteur moyenne de GHS-BUILT-H (grille de 100 m), minimum 2,5 m ;
  - use         : 1 résidentiel, 2 non résidentiel (0 hors domaine) ;
  - epoch       : période de construction, 1 avant 1980 ... 5 de 2010 à 2020 (0 hors domaine) ;
  - area, perimeter, shapefactor.
Sur Earth Engine, chaque bâtiment est un POINT (son centroïde), pas un polygone : on l'apparie
à une empreinte s'il tombe dedans. La hauteur vient d'une grille de 100 m : tous les bâtiments
d'une même maille ont la même hauteur. C'est donc une hauteur de quartier, pas de bâtiment,
et c'est un modèle, pas une mesure (le JRC annonce une MAE de 2,9 m et une sous-estimation générale).
Couverture : faible en Chine et dans une partie de l'Asie centrale (d'après le catalogue).

Dépendances : pip install earthengine-api shapely
"""
import ee
from shapely.geometry import Point

from connexion_ee import initialiser_ee
from demo_osm_patch import EXEMPLES, emprise

DOSSIER_EE = "projects/sat-io/open-datasets/JRC/GHS-OBAT"

# Code pays de chaque ville So2Sat (train, validation, test). Hong Kong est dans la collection de la Chine.
PAYS_VILLES = {
    "amsterdam": "NLD", "beijing": "CHN", "berlin": "DEU", "bogota": "COL", "buenosaires": "ARG",
    "cairo": "EGY", "capetown": "ZAF", "caracas": "VEN", "changsha": "CHN", "chicago": "USA",
    "cologne": "DEU", "dhaka": "BGD", "dongying": "CHN", "hongkong": "CHN", "islamabad": "PAK",
    "istanbul": "TUR", "kyoto": "JPN", "lima": "PER", "lisbon": "PRT", "london": "GBR",
    "losangeles": "USA", "madrid": "ESP", "melbourne": "AUS", "milan": "ITA", "nanjing": "CHN",
    "newyork": "USA", "orangitown": "PAK", "paris": "FRA", "philadelphia": "USA", "qingdao": "CHN",
    "quezon": "PHL", "riodejaneiro": "BRA", "rome": "ITA", "salvador": "BRA", "saopaulo": "BRA",
    "shanghai": "CHN", "shenzhen": "CHN", "tokyo": "JPN", "vancouver": "CAN", "washingtondc": "USA",
    "wuhan": "CHN", "zurich": "CHE",
    "guangzhou": "CHN", "jakarta": "IDN", "moscow": "RUS", "mumbai": "IND", "munich": "DEU",
    "nairobi": "KEN", "sanfrancisco": "USA", "santiago": "CHL", "sydney": "AUS", "tehran": "IRN",
}


def collection(iso3):
    return ee.FeatureCollection(f"{DOSSIER_EE}/GHS_OBAT_GPKG_{iso3}_E2020_R2024A_V1_0")


def batiments_ghsobat(bbox, iso3):
    """Étape 3 : les bâtiments GHS-OBAT dont le centroïde tombe dans le carré.

    Chaque bâtiment est un dictionnaire :
      geometrie   : point shapely en lon/lat (centroïde de l'empreinte Overture)
      hauteur_m   : hauteur GHS-BUILT-H de la maille de 100 m (m), None si absente
      surface_m2  : surface de l'empreinte Overture
      usage       : 1 résidentiel, 2 non résidentiel, 0 hors domaine
      epoque      : 1 avant 1980, 2 1980-1990, 3 1990-2000, 4 2000-2010, 5 2010-2020, 0 hors domaine
    """
    initialiser_ee()
    s, w, n, e = bbox
    objets = collection(iso3).filterBounds(ee.Geometry.Rectangle([w, s, e, n])).getInfo()["features"]
    batiments = []
    for objet in objets:
        x, y = objet["geometry"]["coordinates"]
        p = objet["properties"]
        h = p.get("height")
        batiments.append({
            "geometrie": Point(x, y),
            "hauteur_m": float(h) if h is not None and h > 0 else None,
            "surface_m2": p.get("area"),
            "usage": p.get("use"),
            "epoque": p.get("epoch"),
        })
    return batiments


if __name__ == "__main__":
    for nom, lat, lon in EXEMPLES:
        bats = batiments_ghsobat(emprise(lat, lon), "KEN" if "Nairobi" in nom or "Kibera" in nom else "FRA")
        hauteurs = sorted(b["hauteur_m"] for b in bats if b["hauteur_m"])
        print(f"{nom} : {len(bats)} bâtiments, hauteur médiane {hauteurs[len(hauteurs) // 2] if hauteurs else None}")
