# PFE : enrichissement textuel de So2Sat-LCZ42

## Objectif

Ajouter des descriptions textuelles aux patches So2Sat-LCZ42 pour entraîner un
modèle fondation vision-langage de télédétection à prédire les LCZ (Local Climate Zones).
Référence actuelle : 69 % avec CROMA.

## Données

- Patches Sentinel-2 de 32 x 32 px à 10 m, soit des carrés de 320 m. Environ 352k patches.
- Géoréférencement : version v4 (geoloc) de So2Sat.
- Pas d'imagerie très haute résolution : trop lent à cette échelle.

## Pipeline

1. Géolocaliser chaque patch, puis calculer son emprise de 320 m.
2. Extraire des attributs par patch :
   - OSM / Overture : bâtiments, étages, usage du sol, routes, eau, végétation.
   - Hauteur des bâtiments : EUBUCCO v0.2 en Europe (DuckDB sur Parquet, par région NUTS) ;
     OSM + Microsoft Global ML Building Footprints ailleurs ; GHSL en complément.
     GlobalBuildingAtlas a été testé et jugé peu fiable.
   - Plus tard : climat (ERA5), température de surface (Landsat), Wikipedia.
3. Générer du texte : règles à la SkyScript (tags OSM) + statistiques à la
   ChatEarthNet, puis reformulation éventuelle par un LLM.
4. Entraînement contrastif (GeoLangBind / Llama3-MS-CLIP, perte WINCEL), puis ablations.

## Conventions

- Hauteurs en classes (par ex. bas / moyen / haut), pas en mètres.
- Pour les LCZ, raisonner en surfaces et en densités, pas en nombre d'objets.
- Les API publiques (OSM, Overpass) ne servent qu'aux tests sur quelques points.
  À l'échelle du jeu de données, utiliser des extraits locaux (Geofabrik, Parquet Overture).
- Le texte sert de supervision à l'entraînement. Utiliser les attributs aussi à
  l'inférence reste une question ouverte.
- Code et commentaires en français.
- **Protocole ML** : toute mise au point (choix des sources, poids, seuils, analyses qui regardent le label LCZ)
  se fait sur le **train** So2Sat ; la validation sert de contrôle avec les poids figés ; **le test reste verrouillé**
  jusqu'à l'évaluation finale. Le hors-distribution se simule en laissant une ville ou un climat de côté dans le train.
- **Pas de fusion des bâtiments** : une seule source d'empreintes par patch (EUBUCCO > OSM complet > GBA > Microsoft
  en dernier recours). Nombre, taille moyenne et écart-type des bâtiments sont des attributs LCZ. Seules les hauteurs
  sont combinées entre sources.

## Fichiers

- `demo_osm_patch.py` : test sur 3 lieux (Paris, Nairobi centre, Kibera) qui récupère
  les objets OSM d'un patch et les résume. Il fournit `emprise()` et `EXEMPLES` aux autres scripts.
- `demo_eubucco_patch.py` : bâtiments EUBUCCO v0.2 du patch, par DuckDB sur le Parquet distant
  (s3.eubucco.com, accès anonyme, un fichier par NUTS2, géométries en EPSG:3035).
  Le pré-filtre sur la colonne `bbox` évite de télécharger tout le fichier.
- `demo_microsoft_patch.py` : bâtiments Microsoft du patch.
  - Il trouve la tuile (quadkey de niveau 9) dans `dataset-links.csv`.
  - Les tuiles pèsent environ 100 Mo et sont gardées en cache dans `osm/cache/microsoft/`, qui est ignoré par git.
- `demo_gba_patch.py` : bâtiments GlobalBuildingAtlas, lus via Earth Engine
  (`projects/sat-io/open-datasets/GLOBAL_BUILDING_ATLAS/<tuile de 5°>`).
  Les GeoJSON de Hugging Face sont trop lourds : de 1 à 10 Go par tuile.
- `demo_openbuildings_temporal_patch.py` : Google Open Buildings 2.5D Temporal, lu via Earth Engine.
  - Ce sont des rasters annuels de 2016 à 2023, sans couverture en Europe.
  - Les indicateurs sont calculés sur les pixels, avec un seuil de 0,5 sur `building_presence`.
- `demo_3dglobfp_patch.py` : 3D-GloBFP (Che et al. 2024, ESSD), une hauteur par empreinte (modèle XGBoost, 2020),
  monde entier dont Chine et Le Caire. Cases de grille sur figshare (liste dans Zenodo 15487006), gardées dans
  `cache/3dglobfp/<case>/` + un index Parquet lu par un lecteur shapefile numpy (GDAL trop lent : 6 M bâtiments au Caire).
- `demo_ghsobat_patch.py` : GHS-OBAT (JRC 2025) via Earth Engine, une collection par pays (`PAYS_VILLES`, Hong Kong dans CHN).
  Ce sont des POINTS (centroïdes Overture) avec la hauteur GHS-BUILT-H de la maille de 100 m : hauteur de quartier
  (Kibera : 10,8 m médiane). Microsoft n'a AUCUNE hauteur en Égypte (vérifié sur les versions 2026-02 et 2026-11).
- `demo_dynamicworld_patch.py` : Dynamic World (Sentinel-2, 10 m, 9 classes, depuis 2015), via Earth Engine.
  - Il sert à vérifier que le patch n'a pas changé entre l'image So2Sat (2017 supposé) et la date de chaque source.
  - Limite : en ville dense, 100 % des pixels sont « bâti » chaque année, donc on ne voit que les changements en bordure de ville.
- `changements_patch.py` : un patch a-t-il changé depuis 2017 ? Séries annuelles Dynamic World, Esri et Open Buildings
  (une requête Earth Engine par ville et par année, cache `cache/changements/`), bruit par climat, détection (gain durable,
  deux détecteurs d'accord), `DATES_SOURCES` et `sources_valides()`.
  `changements_quartiers_so2sat.ipynb` : l'applique au train (66 patches + 30 par ville), vérification à l'œil,
  comparaison pipeline « toutes sources » / « sources datées ». Écrit `resultats/changements_so2sat_training_*`.
- `groupes_batiments.py` : mitoyenneté, sans fusionner les bâtiments. Groupes de bâtiments contigus (tolérance 1 m),
  `attributs_groupes()` (groupes par ha, bâtiments par groupe, % de bâti mitoyen) ; `lire_cache()` relit les sources
  du notebook principal. `mitoyennete_so2sat.ipynb` : évaluation sur les 66 patches (`..._groupes.csv`).
  Attributs distincts du nombre de bâtiments : pas de somme pondérée entre bâtiments et blocs Microsoft.
- `hauteurs_lacunes_so2sat.ipynb` : Le Caire, Chine, Asie (337 patches du train hors des 66) : couverture, justesse face au tag
  OSM `height`, cohérence hauteur ET densité avec le label LCZ (règle fixe, logistique hors ville, AUC), variantes de la moyenne.
  `API_OSM` / `TELECHARGER_GLOBFP` = False : cache seulement. Écrit `resultats/hauteurs_lacunes_so2sat_training_*`.
- `hauteurs_batiments.py` : choix de la source d'empreintes d'un patch, lecture des hauteurs de chaque source sous
  ces empreintes, calibration (MAE face aux hauteurs gouvernementales d'EUBUCCO ou au tag `height` d'OSM),
  hauteur retenue (gouv > étages gouv x 3 m > OSM height (building:levels non utilisé) > moyenne pondérée 1/MAE² sans aberrants > EUBUCCO estimée),
  évaluation en laissant une ville ou un climat de côté, attributs finaux par patch.
- `comparaison_sources_patches_so2sat.ipynb` : applique tout cela à de vrais patches du train (variable `SPLIT`),
  tirés par climat (Köppen) et par LCZ. Écrit `resultats/patches_so2sat_<split>_*`, dont `..._attributs.csv`
  (une ligne par patch) et `patches_so2sat_training_calibration.csv` (poids relus en validation/test).
  `comparaison_sources_patches_so2sat_kaggle.ipynb` : mêmes cellules, plus une partie 0 pour Kaggle.
- `connexion_ee.py` : connexion Earth Engine. Le projet Google Cloud est lu dans `EE_PROJECT`, sinon c'est le projet par défaut de l'authentification.
- `comparaison_sources.ipynb` : compare les 5 sources avec les mêmes indicateurs :
  surface bâtie, part des hauteurs connues, classes bas / moyen / haut.
  - Il écrit dans `osm/resultats/` : le CSV, la figure de comparaison et la courbe d'évolution d'Open Buildings.
  - Il est enregistré avec ses sorties.
- Dépendances : `pip install duckdb shapely pandas matplotlib earthengine-api`.
- Données So2Sat : `IRD/data/` (`../../data` depuis `osm/`, ou variable `SO2SAT_DIR`). Dans ces fichiers officiels,
  `tfw` est un world file `[10, 0, 0, -10, x, y]` (centre du pixel nord-ouest, ligne 0 au nord) ; les fichiers par
  continent du reste du projet sont en ordre GDAL. Le notebook détecte le format.
- EUBUCCO : `region_nuts_point()` (GISCO NUTS2 2021, 2016 pour le Royaume-Uni). Origine des hauteurs : `gov-*` en
  France, Pays-Bas, Italie (Latium), Bavière... ; Espagne : hauteur estimée mais étages `gov-spain` ; Londres : tout estimé.
- Python : Anaconda `base` (+ `pyproj`).
- **Splits par villes entières** (`../split_villes.py`) : les fichiers officiels coupent les 10 villes de validation/test en deux.
  On utilise `validation_villes.h5` (Mumbai, Sydney, San Francisco, Munich, Guangzhou) et `testing_villes.h5` (Nairobi, Jakarta,
  Santiago, Téhéran, Moscou : à >= 1 500 km de toute ville du train), avec leurs `_geo.h5` et `split_villes.csv` (traçabilité).
  Le test reste verrouillé (`SPLIT.startswith("testing")` exige `EVALUER_SUR_TEST = True`).
