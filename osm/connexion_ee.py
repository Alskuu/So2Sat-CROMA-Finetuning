"""
Connexion à Google Earth Engine, partagée par demo_gba_patch.py et demo_openbuildings_temporal_patch.py.

Earth Engine demande :
  - un projet Google Cloud où l'API Earth Engine est activée (gratuit pour la recherche) ;
  - des identifiants, de l'une de ces deux façons :
      * en local : un compte Google autorisé (une seule fois : `earthengine authenticate` dans un terminal) ;
      * sur Kaggle ou un serveur : la clé JSON d'un compte de service, dont le contenu est mis dans
        la variable d'environnement EE_SERVICE_ACCOUNT_KEY (sur Kaggle : un secret, voir le notebook).

Le projet est lu dans la variable d'environnement EE_PROJECT. Si elle n'existe pas, Earth Engine prend
le projet de la clé du compte de service, ou à défaut celui enregistré lors de l'authentification.

Dépendance : pip install earthengine-api
"""
import json
import os
from pathlib import Path

import ee

_deja_initialise = False


def initialiser_ee():
    """Ouvre la session Earth Engine (une seule fois par exécution)."""
    global _deja_initialise
    if _deja_initialise:
        return
    projet = os.environ.get("EE_PROJECT")      # None -> projet de la clé, ou par défaut de l'authentification
    cle = os.environ.get("EE_SERVICE_ACCOUNT_KEY")
    if cle:                                    # compte de service : aucune action manuelle
        infos = json.loads(cle)
        identifiants = ee.ServiceAccountCredentials(infos["client_email"], key_data=cle)
        ee.Initialize(identifiants, project=projet or infos["project_id"])
    else:
        try:
            ee.Initialize(project=projet)
        except Exception:                      # identifiants absents ou expirés
            print("Connexion Earth Engine impossible : ouverture de l'authentification Google ...")
            # Sur Kaggle, pas de navigateur local : on colle un code obtenu depuis un lien
            ee.Authenticate(auth_mode="notebook" if Path("/kaggle").exists() else None)
            ee.Initialize(project=projet)
    _deja_initialise = True
