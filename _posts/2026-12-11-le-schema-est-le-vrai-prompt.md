---
layout: post
title: "Le schéma est le vrai prompt"
date: 2026-12-11
categories: module-2
---

Depuis [le dernier billet](/journal/2026/12/03/le-cache-qui-pese-trois-fois-le-modele/), j'ai changé de terrain : fini de regarder sous le capot d'un modèle, je construis une application — un système de question-réponse sur la DSP2, la directive européenne des services de paiement, que j'ai pratiquée des années côté établissement de paiement. Dépôt public : [`rag-dsp2`](https://github.com/Berlimioz/rag-dsp2).

Le RAG commence aujourd'hui. Ce billet parle des trois semaines d'avant, et de leur surprise : rien d'intéressant ne s'est passé dans les prompts.

## Chaque champ du schéma est une invitation à générer

Premier endpoint : un e-mail en texte libre (« peux-tu virer 1 250 € à Dupont, IBAN FR76…, avant vendredi ») devient un ordre de virement structuré et validé. L'API répond dans un schéma imposé, décrit en Pydantic. Mais ce schéma ne décrit pas que la forme : **il dicte ce que le modèle produit.**

J'avais un champ « raison du refus » en texte libre. J'ai mesuré son coût en pensant voir « un peu plus de tokens » : à chaque appel, une justification différente, plausible, jamais la même. Fermé en énumération, le coût redevient prévisible.

Le même piège en pire : j'avais donné comme arguments de mon outil de validation le modèle complet de l'ordre de virement — qui contient un champ `valid`. Je demandais donc au modèle de **fournir la réponse que l'outil devait calculer**, et je l'ai vu la remplir consciencieusement. La sortie finale et les arguments d'un outil sont deux contrats différents.

## Ce que je stocke n'est pas ce que j'envoie

Deuxième endpoint : des conversations persistées dans Postgres, l'historique rejoué à chaque tour puisque le modèle ne se souvient de rien. Mes messages en base portent le rôle et le contenu, mais aussi une date, des compteurs de tokens, un coût. L'API, elle, n'accepte qu'une liste de `{"role", "content"}`.

Je me suis fait prendre deux fois : d'abord un `400 messages.1.usage: Extra inputs`, mon format de stockage envoyé tel quel ; puis, quelques jours plus tard, mes objets issus de la base, qui ne sont même pas convertissables en JSON.

## Une requête, une transaction

Le vrai sujet de cet endpoint n'était pas le LLM, c'était la base. Un tour écrit deux lignes, ma question et la réponse : il faut les écrire **ensemble**, après l'appel, pour qu'une panne ne laisse pas une question orpheline.

C'est là que j'ai regardé en face ce que seize ans d'ORM ne m'avaient jamais imposé : `flush` n'est pas `commit`. J'ai cru mes données enregistrées parce que je les relisais sans problème — une transaction lit ses propres écritures non validées. Elles n'existaient pour personne d'autre.

Mon test préféré du projet vient de là : on simule un dépassement de quota, et on vérifie qu'**aucune ligne n'a été écrite, dans aucune des deux tables**. Il échouait, parce que je validais la conversation avant d'appeler le modèle.

## Une connexion appartient à sa boucle

La découverte du lot. Mon deuxième test a explosé sur un message inconnu — *got Future attached to a different loop* — alors que le premier, identique, passait.

Collision entre deux mécaniques. Un programme asynchrone tourne dans une « boucle d'événements », un objet unique qui arbitre tout ce qui attend, là où Puma me donnait des threads et laissait l'OS arbitrer. Le client de test en crée une, exécute la requête, puis la ferme. Or une connexion Postgres asynchrone **appartient à la boucle qui l'a ouverte** — et mon moteur garde ses connexions dans un pool, exactement comme ActiveRecord et pour la même raison.

Donc : le test 1 rend sa connexion au pool, sa boucle meurt, le test 2 en reçoit une attachée à une boucle fermée. **Le coupable est le test 1**, pas celui qui échoue.

## Le choc des cultures

Je viens de Ruby, et pas seulement de Rails : j'ai passé deux ans sur Roda, un arbre de routage où rien n'est deviné pour vous. Le dépaysement n'est donc pas venu de l'absence de magie — je ne l'attendais pas. Il est venu de deux endroits.

D'abord, l'annotation de type **fait quelque chose**. En Ruby, écrire un type c'est au mieux un commentaire ; ici elle valide l'entrée, produit le schéma de l'API et sert de contrat au modèle. D'où le titre de ce billet : ce que je croyais être de la documentation est devenu la pièce la plus active de mon code.

Ensuite, `async` contamine toute la chaîne d'appels. Avec Puma, la concurrence était l'affaire du serveur et mon code l'ignorait. Là, une fonction asynchrone ne peut être appelée que par une autre fonction asynchrone, et un `await` oublié ne plante pas : la fonction n'est jamais exécutée, et le programme se termine avec succès.

## Ce que ce n'est pas encore

Il n'y a pas une ligne de RAG dans tout ça : une API qui extrait du structuré fiable, tient une conversation en base, traduit les pannes en codes HTTP honnêtes, connaît le coût de chaque requête, et 21 tests qui tournent contre un vrai Postgres en intégration continue.

La suite démarre maintenant, et sa première étape n'appelle aucun modèle : ingérer le corpus. La DSP2 fait 117 articles, et la version structurée de l'Office des publications porte des ancres par article — donc des citations exactes, ce qui n'est pas négociable sur du réglementaire. Je découpe, j'indexe, je mesure. C'est là que la qualité d'un RAG se décide : pas dans le prompt final, mais dans tout ce qui n'est pas le modèle.
