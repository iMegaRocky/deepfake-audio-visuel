import React from "react";
import masque from "./assets/masque.png";
import logo from "./assets/logo_umi_fs.png";

const API = import.meta.env.VITE_API_URL || "http://localhost:8000";

const CATEGORIES = {
  A: { titre: "Aucune manipulation détectée", type: "aucun trucage repéré", detail: "Le visage et la voix restent sous leur seuil." },
  B: { titre: "Manipulation suspectée", type: "voix clonée", detail: "La voix dépasse son seuil. Le visage reste sous le sien." },
  C: { titre: "Manipulation suspectée", type: "visage truqué", detail: "Le visage dépasse son seuil. La voix reste sous le sien." },
  D: { titre: "Manipulation suspectée", type: "visage et voix truqués", detail: "Le visage et la voix dépassent leur seuil." },
};

// AUC : resultats/resultats_visage.csv et resultats/resume_graines.csv, modèles B
const AUC = [
  { nom: "Visage", branche: "visage", connu: 0.999, inconnu: 0.718, test: "Celeb-DF v2" },
  { nom: "Voix, son avec bruit", branche: "voix", connu: 0.977, inconnu: 0.701, test: "In-the-Wild" },
  { nom: "Voix, son propre", branche: "voix", connu: 0.991, inconnu: 0.558, test: "In-the-Wild" },
];

// Trois décimales au besoin : 0,748 ne doit pas s'afficher « 0,75 » à côté du seuil 0,75
const nombre = (n, max = 3) => n.toLocaleString("fr-FR", { minimumFractionDigits: 2, maximumFractionDigits: max });

function taille(octets) {
  const mo = octets / (1024 * 1024);
  return mo < 1 ? `${Math.round(octets / 1024)} Ko` : `${mo.toLocaleString("fr-FR", { maximumFractionDigits: 1 })} Mo`;
}

function lireVerdict(r) {
  if (r.categorie) return CATEGORIES[r.categorie];
  if (r.verdict === "FAUSSE") return { titre: "Manipulation suspectée", type: "type inconnu", detail: "Une partie dépasse son seuil. L'autre n'a pas pu être analysée." };
  return { titre: "Analyse incomplète", type: "type inconnu", detail: "Le visage ou le son manque. Cela ne veut pas dire que la vidéo est réelle." };
}

function Marque() {
  return (
    <svg viewBox="0 0 24 24" width="24" height="24" aria-hidden="true">
      <path d="M11 3C6 3 3.5 7 3.5 11.5S6.5 21 11 21Z" className="marque-visage" />
      <path d="M13 3h2v18h-2zM16.5 6.5h2v11h-2zM20 10h2v4h-2z" className="marque-voix" />
    </svg>
  );
}

function Branche({ nom, branche, resultat, seuil, children }) {
  const score = resultat?.[`score_${branche}`];
  const absent = score === null || score === undefined;
  const suspect = !absent && score >= seuil;
  let etat = "En attente d'une vidéo";
  if (resultat) etat = absent ? "Non analysé" : suspect ? "Au-dessus du seuil" : "Sous le seuil";
  return (
    <div className={`branche ${branche} ${suspect ? "suspect" : ""}`}>
      <h4>{nom}</h4>
      <p className="score">{absent ? "–" : nombre(score)}</p>
      <div className="jauge" aria-hidden="true">
        <div className="jauge-piste"><div style={{ transform: `scaleX(${absent ? 0 : score})` }} /></div>
        <span className="jauge-seuil" style={{ left: `${seuil * 100}%` }} />
      </div>
      <p className="etat"><strong>{etat}</strong><span>seuil {nombre(seuil)}</span></p>
      {children}
    </div>
  );
}

function Resultat({ resultat, chargement }) {
  const verdict = resultat && lireVerdict(resultat);
  const ton = resultat ? resultat.categorie || (resultat.verdict === "FAUSSE" ? "D" : "incomplet") : "attente";
  const nb = resultat?.visages_detectes ?? 0;
  return (
    <div className="panneau resultat" aria-live="polite" aria-busy={chargement}>
      <div className={`verdict ton-${ton}`}>
        <h3>{chargement ? "Analyse en cours" : verdict ? verdict.titre : "Le verdict s'affichera ici"}</h3>
        <p>{chargement ? "Lecture des visages, puis de la voix." : verdict ? verdict.detail : "Chaque partie reçoit un score de 0 (réel) à 1 (faux)."}</p>
        {chargement && <div className="progression" aria-hidden="true"><span /></div>}
      </div>

      <div className="branches">
        <Branche nom="Visage" branche="visage" resultat={resultat} seuil={resultat?.seuil_visage ?? 0.3}>
          <div className="images-lues" aria-hidden="true">
            {Array.from({ length: 8 }, (_, i) => <i key={i} className={i < nb ? "lue" : ""} />)}
          </div>
          <p className="note">{resultat ? `Visage trouvé : ${nb} sur 8 images` : "8 images réparties dans la vidéo"}</p>
        </Branche>
        <span className="ou">ou</span>
        <Branche nom="Voix" branche="voix" resultat={resultat} seuil={resultat?.seuil_voix ?? 0.75}>
          <p className="note">{resultat && resultat.score_voix === null ? "Aucun son lisible dans cette vidéo" : "4 secondes de son, lues comme une image"}</p>
        </Branche>
      </div>

      {resultat && (
        <p className="categorie">
          {resultat.categorie ? <>Catégorie <strong>{resultat.categorie}</strong> : {verdict.type}</> : "Catégorie non déterminée"}
        </p>
      )}
      <p className="avertissement">
        Résultat indicatif. Le modèle peut se tromper, surtout sur des deepfakes inconnus. Un score n'est pas une probabilité.
      </p>
    </div>
  );
}

function Analyse() {
  const [fichier, setFichier] = React.useState(null);
  const [apercu, setApercu] = React.useState(null);
  const [apercuIllisible, setApercuIllisible] = React.useState(false);
  const [survol, setSurvol] = React.useState(false);
  const [chargement, setChargement] = React.useState(false);
  const [erreur, setErreur] = React.useState("");
  const [resultat, setResultat] = React.useState(null);
  const champ = React.useRef(null);

  React.useEffect(() => {
    if (!fichier) return;
    const url = URL.createObjectURL(fichier);
    setApercu(url);
    setApercuIllisible(false);
    return () => URL.revokeObjectURL(url);
  }, [fichier]);

  function choisir(nouveau) {
    if (!nouveau || chargement) return;      // sinon le résultat s'afficherait sous une autre vidéo
    setErreur("");
    setResultat(null);
    setFichier(nouveau);
  }

  async function analyser() {
    setChargement(true);
    setErreur("");
    setResultat(null);
    try {
      const donnees = new FormData();
      donnees.append("video", fichier);
      const reponse = await fetch(`${API}/analyser`, { method: "POST", body: donnees });
      const contenu = await reponse.json().catch(() => null);
      if (!reponse.ok || !contenu) {
        throw new Error(typeof contenu?.detail === "string" ? contenu.detail : "Le serveur n'a pas pu analyser cette vidéo.");
      }
      setResultat(contenu);
    } catch (e) {
      setErreur(e instanceof TypeError ? `Le serveur ne répond pas. Lancez-le sur ${API}, puis réessayez.` : e.message);
    } finally {
      setChargement(false);
    }
  }

  return (
    <div className="analyse">
      <div className="panneau">
        <div
          className={`depot ${survol ? "survol" : ""} ${fichier ? "rempli" : ""}`}
          onDragOver={(e) => { e.preventDefault(); setSurvol(true); }}
          onDragLeave={(e) => { if (!e.currentTarget.contains(e.relatedTarget)) setSurvol(false); }}
          onDrop={(e) => { e.preventDefault(); setSurvol(false); choisir(e.dataTransfer.files[0]); }}
        >
          <input
            ref={champ}
            id="video"
            type="file"
            accept="video/*,.mkv,.avi"
            disabled={chargement}
            onClick={(e) => { e.target.value = ""; }}
            onChange={(e) => choisir(e.target.files[0])}
          />
          {!fichier && (
            <label htmlFor="video" className="depot-vide">
              <strong>Déposez une vidéo ici</strong>
              <span>ou cliquez pour la choisir</span>
            </label>
          )}
          {fichier && apercu && !apercuIllisible && (
            <video key={apercu} src={apercu} controls preload="metadata" onError={() => setApercuIllisible(true)} />
          )}
          {fichier && apercuIllisible && <p className="sans-apercu">Le navigateur ne peut pas afficher ce fichier. L'analyse reste possible.</p>}
        </div>

        {fichier ? (
          <div className="fichier">
            <span title={fichier.name}>{fichier.name}</span>
            <span className="fichier-taille">{taille(fichier.size)}</span>
            <button type="button" className="lien" disabled={chargement} onClick={() => champ.current.click()}>Changer</button>
          </div>
        ) : (
          <p className="formats">mp4, mov, avi, mkv ou webm, 100 Mo maximum</p>
        )}

        <button type="button" className="bouton principal large" onClick={analyser} disabled={!fichier || chargement}>
          {chargement ? "Analyse en cours" : "Analyser la vidéo"}
        </button>

        {erreur && <p className="erreur" role="alert">{erreur}</p>}

        <ul className="conseils">
          <li>Une seule personne, visage de face, au moins 4 secondes de parole</li>
          <li>Une vidéo du test ou filmée avec l'accord de la personne, jamais une vidéo d'entraînement</li>
          <li>La vidéo reste sur le serveur local et elle est effacée après l'analyse</li>
        </ul>
      </div>

      <Resultat resultat={resultat} chargement={chargement} />
    </div>
  );
}

function Case({ lettre, titre, children }) {
  return (
    <td className={`cas ton-${lettre}`}>
      <span className="lettre">{lettre}</span>
      <strong>{titre}</strong>
      <span>{children}</span>
    </td>
  );
}

export default function App() {
  const position = (auc) => `${(auc - 0.5) * 200}%`;
  return (
    <>
      <header className="entete">
        <div className="cadre">
          <a className="nom" href="#top"><Marque />Deepfake V2</a>
          <nav aria-label="Navigation principale">
            <a href="#analyse">Analyse</a>
            <a href="#methode">Méthode</a>
            <a href="#resultats">Résultats</a>
            <a href="#limites">Limites</a>
          </nav>
        </div>
      </header>

      <main id="top">
        <section className="accueil">
          <div className="cadre">
            <div className="accueil-texte">
              <h1>Détecter les deepfakes par le <span className="mot-visage">visage</span> et la <span className="mot-voix">voix</span></h1>
              <p>
                Un réseau regarde les visages, un autre écoute le son. Si l'un des deux paraît suspect,
                la vidéo est signalée.
              </p>
              <div className="actions">
                <a className="bouton clair" href="#analyse">Analyser une vidéo</a>
                <a className="bouton contour" href="#methode">Voir la méthode</a>
              </div>
            </div>
            <img className="masque" src={masque} width="771" height="764" alt="Un visage coupé en deux : maillage bleu à gauche, spectrogramme rouge à droite" />
          </div>
          <dl className="cadre reperes">
            <div><dt>vidéos bien classées, réelles ou fausses, sur le test FakeAVCeleb</dt><dd>279 sur 289</dd></div>
            <div><dt>de F1 macro, avec un intervalle à 95 % de 0,923 à 0,977</dt><dd>0,953</dd></div>
            <div><dt>réelle, voix clonée, visage truqué, ou les deux</dt><dd>4 cas</dd></div>
          </dl>
        </section>

        <section id="probleme">
          <div className="cadre">
            <h2>Un deepfake peut truquer le visage, la voix, ou les deux</h2>
            <p className="chapeau">
              Un détecteur qui regarde seulement l'image laisse passer une voix clonée. Un détecteur qui écoute seulement
              le son laisse passer un visage truqué. Nous vérifions les deux.
            </p>
            <table className="croise">
              <thead>
                <tr><td /><th scope="col">Voix réelle</th><th scope="col">Voix fausse</th></tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row">Visage réel</th>
                  <Case lettre="A" titre="Vidéo réelle">Rien n'est truqué</Case>
                  <Case lettre="B" titre="Voix clonée">Le visage est réel, le son est faux</Case>
                </tr>
                <tr>
                  <th scope="row">Visage faux</th>
                  <Case lettre="C" titre="Visage truqué">L'image est fausse, la voix est réelle</Case>
                  <Case lettre="D" titre="Les deux">Le visage et la voix sont faux</Case>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <section id="analyse" className="teinte">
          <div className="cadre">
            <h2>Analyser une vidéo</h2>
            <Analyse />
          </div>
        </section>

        <section id="methode">
          <div className="cadre">
            <h2>Deux réseaux séparés, une seule règle</h2>
            <p className="chapeau">
              Chaque réseau donne un score entre 0 (réel) et 1 (faux). Nous ne faisons pas de moyenne : une seule partie
              suspecte suffit pour signaler la vidéo.
            </p>
            <div className="methode">
              <div className="voie visage">
                <h3>Visage</h3>
                <ol>
                  <li><strong>8 images</strong>réparties dans la vidéo</li>
                  <li><strong>Visage recadré</strong>détecteur de Haar, 224 × 224</li>
                  <li><strong>EfficientNetB0</strong>pré-entraîné, puis affiné</li>
                  <li><strong>Moyenne</strong>des scores des images</li>
                </ol>
              </div>
              <div className="voie voix">
                <h3>Voix</h3>
                <ol>
                  <li><strong>4 secondes</strong>de son à 16 kHz</li>
                  <li><strong>Spectrogramme</strong>log-Mel, 128 × 128</li>
                  <li><strong>Petit CNN</strong>entraîné par nous</li>
                  <li><strong>Score</strong>de la voix</li>
                </ol>
              </div>
              <div className="decision">
                <h3>Décision</h3>
                <p className="regle">
                  <span className="mot-visage">visage ≥ 0,30</span>
                  <span>ou</span>
                  <span className="mot-voix">voix ≥ 0,75</span>
                </p>
                <p>La vidéo est alors dite fausse. Les seuils sont choisis sur la validation. S'il manque le visage ou le son, l'application ne répond jamais « réelle ».</p>
              </div>
            </div>
          </div>
        </section>

        <section id="resultats" className="teinte">
          <div className="cadre">
            <h2>Très bon sur les données connues, limité ailleurs</h2>
            <div className="resultats">
              <figure>
                <figcaption>
                  <strong>AUC de chaque réseau, du connu à l'inconnu</strong>
                  <span>0,5 correspond au hasard et 1 à un classement parfait</span>
                </figcaption>
                <div className="legende" aria-hidden="true">
                  <span><i className="point creux" />FakeAVCeleb, connu</span>
                  <span><i className="point" />jeu jamais vu</span>
                </div>
                <ul className="chutes">
                  {AUC.map((l) => (
                    <li key={l.nom} className={l.branche}>
                      <p><strong>{l.nom}</strong><span>{l.test}</span></p>
                      <div className="chute">
                        <i className="trait" style={{ left: position(l.inconnu), right: `calc(100% - ${position(l.connu)})` }} />
                        <i className="point" style={{ left: position(l.inconnu) }} />
                        <i className="point creux" style={{ left: position(l.connu) }} />
                        <span style={{ left: position(l.inconnu) }}>{nombre(l.inconnu)}</span>
                        <span style={{ left: position(l.connu) }}>{nombre(l.connu)}</span>
                      </div>
                    </li>
                  ))}
                </ul>
                <div className="axe" aria-hidden="true"><span>0,5 hasard</span><span>0,75</span><span>1</span></div>
                <p className="source">Visage : un entraînement. Voix : moyenne de cinq entraînements.</p>
              </figure>

              <dl className="chiffres">
                <div><dd>96,5 %</dd><dt>de verdicts réel ou faux corrects sur FakeAVCeleb</dt></div>
                <div><dd>93,1 %</dd><dt>de types A, B, C ou D exacts, contre 25 % au hasard</dt></div>
                <div><dd>77 %</dd><dt>des vraies vidéos de Celeb-DF v2 accusées à tort par le visage, au seuil 0,30</dt></div>
              </dl>
            </div>

            <div className="defile" tabIndex="0" role="region" aria-label="Lecture des résultats">
              <table className="lecture">
                <thead><tr><th scope="col">Ce qu'on teste</th><th scope="col">Ce qu'on observe</th><th scope="col">Ce qu'on en retient</th></tr></thead>
                <tbody>
                  <tr><td>Erreurs sur FakeAVCeleb</td><td>10 sur 289, dont 8 fausses alertes</td><td>Le système accuse plus souvent à tort qu'il ne laisse passer un faux</td></tr>
                  <tr><td>Visage truqué (C et D)</td><td>Toutes les vidéos sont signalées</td><td>La branche visage est très fiable sur ce jeu de test</td></tr>
                  <tr><td>Deepfakes inconnus</td><td>AUC de 0,558 à 0,718</td><td>La généralisation reste la limite principale</td></tr>
                </tbody>
              </table>
            </div>
          </div>
        </section>

        <section id="limites">
          <div className="cadre">
            <h2>Ce que nos résultats permettent de dire</h2>
            <div className="limites">
              <div>
                <h3>Nous pouvons dire</h3>
                <ul>
                  <li>Sur FakeAVCeleb, le système distingue bien les quatre cas.</li>
                  <li>Un deuxième jeu de données semble aider le visage sur des vidéos inconnues (+0,045 d'AUC, un seul entraînement).</li>
                  <li>Entraîner la voix avec des sons abîmés la rend plus résistante au bruit.</li>
                  <li>On sait toujours si l'alerte vient du visage ou de la voix.</li>
                </ul>
              </div>
              <div>
                <h3>Nous ne pouvons pas dire</h3>
                <ul>
                  <li>Que le système détecte tous les deepfakes : il baisse nettement sur des données inconnues.</li>
                  <li>Que la fusion marche partout : elle est évaluée seulement sur FakeAVCeleb.</li>
                  <li>Qu'une alerte est une preuve : de vraies vidéos inconnues sont souvent accusées à tort.</li>
                  <li>Qu'un score est une probabilité : le résultat reste indicatif.</li>
                </ul>
              </div>
            </div>
          </div>
        </section>
      </main>

      <footer>
        <div className="cadre">
          <img src={logo} width="738" height="276" alt="Université Moulay Ismaïl, Faculté des Sciences" />
          <div>
            <p><strong>Ahmed Yassine Metkoul et Manal Nafea</strong></p>
            <p>Encadrés par Pr. Oussama Hmidani et Pr. Ismaili Alaoui El Mehdi</p>
            <p>Projet de Master, 2026–2027</p>
          </div>
          <p className="pied-note">Démonstration académique. Elle ne certifie pas l'authenticité d'une vidéo.</p>
        </div>
      </footer>
    </>
  );
}
