# Intégrer les modèles V2 dans l'application React

React ne lit pas les fichiers `.keras`. L'application envoie donc la vidéo à un petit serveur Python, qui renvoie le verdict :

`React → serveur.py → predire.py → les deux modèles → réponse JSON`

## 1. Contenu

| Fichier | Rôle |
|---|---|
| `modeles/` | Modèle visage B et modèle voix B |
| `predire.py` | Prépare la vidéo, calcule les scores et décide |
| `serveur.py` | Reçoit la vidéo envoyée par React |
| `videos_test.csv` | 11 vidéos à tester, avec les réponses attendues |
| `resultats/` | Chiffres et figures pour la page « Résultats » |

## 2. Installer et lancer

Il faut **Python 3.12** et **ffmpeg** (Mac : `brew install ffmpeg`, Windows : `winget install Gyan.FFmpeg`).

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn serveur:app --port 8000
```

Sous Windows : `py -3.12 -m venv venv`, puis `venv\Scripts\activate`.

Garde les versions de `requirements.txt` : le modèle voix ne s'ouvre pas avec Keras 3.13.
Pour essayer sans React, ouvre http://localhost:8000/docs.

## 3. Appeler le serveur depuis React

```jsx
async function analyserVideo(fichier) {
  const donnees = new FormData();
  donnees.append("video", fichier);
  const reponse = await fetch("http://localhost:8000/analyser", { method: "POST", body: donnees });
  const resultat = await reponse.json();
  if (!reponse.ok) throw new Error(typeof resultat.detail === "string" ? resultat.detail : "Analyse impossible.");
  return resultat;
}
```

Ne mets pas `Content-Type` à la main : le navigateur le fait. Exemple de réponse :

```json
{
  "verdict": "FAUSSE", "categorie": "B",
  "score_visage": 0.003, "score_voix": 0.995,
  "seuil_visage": 0.3, "seuil_voix": 0.75, "visages_detectes": 8
}
```

| Valeur | À afficher |
|---|---|
| `REELLE` | Aucune manipulation détectée |
| `FAUSSE` | Manipulation suspectée |
| `INCOMPLETE` | Analyse incomplète : visage ou son absent. **Ne pas écrire « réelle ».** |

- Catégorie : A = rien, B = voix, C = visage, D = les deux. Elle vaut `null` s'il manque le visage ou le son.
- Un score vaut `null` si le visage ou le son est absent.
- Un score n'est pas une probabilité exacte. Écris « score 0,99 », pas « sûr à 99 % ».
- Affiche toujours : « Résultat indicatif. Le modèle peut se tromper, surtout sur des deepfakes inconnus. »

## 4. Données à tester

### Test 1 : vérifier l'intégration (obligatoire)

`videos_test.csv` contient 11 vidéos du **test** FakeAVCeleb : 2 par catégorie, 2 erreurs connues et 1 vidéo sans visage détecté.
Donne le dossier qui contient `RealVideo-RealAudio` :

```bash
python predire.py --tester "chemin/vers/FakeAVCeleb"
```

Il faut `11/11 verdicts identiques`, avec des écarts de score proches de 0. Les deux erreurs connues doivent **rester** des erreurs : on vérifie que l'application donne les mêmes réponses que le modèle, pas qu'il est parfait.
Envoie ensuite quelques-unes de ces vidéos depuis React : le verdict doit être le même.

### Test 2 : cas particuliers

| Fichier | Résultat normal |
|---|---|
| Vidéo sans son | `INCOMPLETE`, ou `FAUSSE` si le visage est suspect |
| Vidéo sans visage | `INCOMPLETE`, ou `FAUSSE` si la voix est suspecte |
| Fichier `.txt` | Message « Format non accepté » |

### Test 3 : vraies vidéos (pour la démo)

Filmez 5 à 10 courtes vidéos avec l'accord des personnes : visage de face, une seule personne, au moins 4 secondes de parole. Testez aussi leur version envoyée par WhatsApp.
Notez toutes les réponses, même fausses. Ces vidéos sont réelles : chaque `FAUSSE` est une fausse alerte. **Ne changez pas les seuils après ce test.**

N'utilise pas les vidéos d'entraînement pour montrer que le modèle marche : il les connaît déjà.

## 5. Chiffres pour la page « Résultats »

| Mesure (modèles B) | Résultat |
|---|---|
| Vidéo réelle ou fausse, FakeAVCeleb (289 vidéos) | 96,5 %, F1 macro 0,953 |
| Visage, dataset inconnu (Celeb-DF v2) | AUC 0,718 |
| Voix, dataset inconnu (In-the-Wild), 5 graines | AUC 0,558 propre, 0,701 avec bruit |

AUC : 0,5 = hasard, 1 = parfait. Le modèle est bon sur FakeAVCeleb et limité sur des deepfakes inconnus.
La ligne voix est une moyenne de 5 autres entraînements ; le modèle livré ici obtient 0,669 et 0,708.

## 6. Si ça bloque

| Message | Solution |
|---|---|
| `could not be deserialized` | Mauvaise version de Keras : réinstalle `requirements.txt` |
| `No such file or directory: 'ffmpeg'` | ffmpeg n'est pas installé ou pas dans le PATH |
| Erreur `CORS` | React doit tourner sur `localhost` ou `127.0.0.1` |
| `Failed to fetch` | Le serveur n'est pas lancé sur le port 8000 |
