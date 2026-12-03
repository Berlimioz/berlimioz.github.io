---
layout: post
title: "Le cache qui pèse trois fois le modèle"
date: 2026-12-03
categories: module-1
---

J'ai bouclé cette semaine le premier module de ma formation aux LLM : « comprendre ce qu'il y a dedans ». Depuis [le dernier billet](/journal/2026/11/27/un-gpt-from-scratch/) — un GPT entraîné from scratch sur du Shakespeare — j'ai couvert deux gros morceaux : le KV cache, que j'ai codé et mesuré sur ma machine, et le pipeline complet de fabrication d'un assistant (la fameuse vidéo de 3h30 d'Andrej Karpathy, [*Deep Dive into LLMs like ChatGPT*](https://www.youtube.com/watch?v=7xTGNNLPyMI)). Voilà ce qui m'en reste, chiffres à l'appui.

## Le problème : générer, c'est tout refaire

Un modèle de langage génère un token à la fois. Et à chaque token, la version naïve refait **tout le calcul depuis le début** : pour produire le token n° 50, on retraite les 49 précédents, qu'on avait pourtant déjà traités 49 fois.

Sur mon petit GPT (618 817 paramètres), j'ai compté : générer 58 tokens naïvement, c'est 6 003 passages de tokens dans les couches du réseau. Avec le cache : 189. Et une passe d'*entraînement* sur 64 tokens : 192. Autrement dit, générer avec le cache coûte le même travail par token que l'entraînement — un passage chacun — alors que la version naïve retraite chaque token une trentaine de fois pour rien.

La forme générale est facile à retenir : générer 100 tokens sans cache = 1 + 2 + … + 100 = **5 050 passages**. Avec cache : **100**. Le premier token est refait 99 fois pour rien.

La parade s'appelle le **KV cache** : on garde en mémoire les résultats intermédiaires de l'attention (les fameux K et V) pour chaque token déjà traité, et chaque nouveau token ne calcule que sa propre ligne. C'est un échange : **on paie de la mémoire pour économiser du calcul.**

## Ce que mes mesures m'ont appris (et que je n'attendais pas)

Premier résultat déroutant : sur mon petit modèle, le cache divise les calculs par 30… et le chrono par **1,05**. Presque rien. L'explication : sur un modèle minuscule, le temps ne part pas dans l'arithmétique mais dans le coût fixe de chaque appel aux couches — et le cache ne réduit pas le nombre d'appels, seulement le travail de chacun. Une optimisation peut être réelle et invisible, si on mesure au mauvais endroit.

Deuxième mesure, plus parlante : sur ma machine, le **prefill** (traiter le prompt d'entrée, tous les tokens d'un coup) tourne à 0,065 ms par token ; le **decode** (générer, un token à la fois) à 3,79 ms par token. **Un facteur 59.** Même modèle, même arithmétique par token. La différence : en prefill, les poids du modèle sont lus une fois pour tous les tokens du prompt ; en decode, ils sont relus en entier *pour chaque token généré*. Vérifié sur un vrai modèle (Llama 3.1 8B via Ollama) : mon decode plafonne à ~68 tokens/s, soit 68 × 4,9 Go de poids = **336 Go/s de lecture mémoire — 84 % de ce que ma machine sait faire**. Le processeur s'ennuie ; c'est la mémoire qui est saturée. Générer du texte n'est pas un problème de calcul, c'est un problème de bande passante.

Troisième surprise, la plus contre-intuitive : **l'ordre de grandeur du cache**. Sur mon modèle jouet, il pèse 192 Ko face à 2,7 Mo de poids — anecdotique, 7 %. J'en avais conclu « un peu de mémoire en plus ». Erreur de magnitude : sur le Llama 8B de ma machine, avec le contexte plein (128 000 tokens), le KV cache pèse **16 Go**… pour un modèle dont les poids, compressés, pèsent **4,9 Go**. Le cache pèse plus de trois fois le modèle. Et contrairement aux poids, partagés entre tous les utilisateurs d'un serveur, le cache est **privé à chaque conversation**. C'est lui qui borne le nombre d'utilisateurs simultanés d'un serveur d'inférence — pas la taille du modèle.

## Comment on fabrique un assistant (en trois étages)

L'autre moitié du module : comprendre ce qui sépare un « modèle de langage » de ChatGPT. Trois étages.

**Le pretraining** produit un modèle « base » : des trillions de tokens du web, un seul objectif, prédire le suivant. Ce qui en sort ne répond pas aux questions — ça *complète du texte*. Posez-lui une question, il risque de la continuer par trois autres questions, parce que c'est à ça que ressemblent les listes de questions sur internet. Ses connaissances sont réelles mais diffuses : 15 billions de tokens compressés dans quelques milliards de paramètres, un taux de compression qui interdit le mot-à-mot. Karpathy appelle ça une *vague recollection* — un souvenir flou, par opposition au contexte, qui est une mémoire de travail exacte.

**Le SFT** (supervised fine-tuning) transforme le compléteur en interlocuteur : on continue l'entraînement sur des dizaines de milliers de conversations exemplaires, rédigées par des humains payés pour ça — des *labelers* suivant un cahier des charges, pas des experts. J'ai trouvé ça vertigineux : quand on parle à un assistant, on parle à une **simulation statistique d'un labeler**. Le ton assuré est appris — y compris quand le savoir derrière n'y est pas. C'est la racine structurelle des hallucinations : les conversations d'entraînement répondent toujours avec aplomb, jamais « aucune idée ». La parade est d'une logique élégante : on interroge automatiquement le modèle pour cartographier ce qu'il ignore, et on ajoute à l'entraînement des exemples où la bonne réponse à *ces* questions-là est « je ne sais pas ».

**Le RL** (reinforcement learning), enfin, pour le raisonnement. Ce qui m'a le plus marquée : on ne fournit au modèle que des paires (problème, réponse attendue) — **jamais le raisonnement**. Il génère des milliers de tentatives, et on renforce celles qui aboutissent. Le raisonnement n'est écrit par personne : il est *découvert*. Et quand on lance ça à grande échelle, des comportements que personne n'a programmés émergent : le modèle se met à se relire, douter, recommencer par un autre bout — et ses réponses s'allongent toutes seules, parce qu'il découvre que réfléchir plus longtemps paie. Dernier étage, le RLHF, pour tout ce qu'aucun programme ne peut vérifier (« cette réponse est-elle agréable ? ») : on entraîne un second réseau à imiter les préférences humaines et il sert de juge. Avec une faille structurelle : un juge en réseau de neurones peut se faire berner, et le modèle finit toujours par trouver comment. On fait donc tourner ce dernier étage brièvement, puis on coupe.

## Ce que ce module n'est pas

Je n'ai rien construit d'utilisable : un GPT de 618 817 paramètres qui marmonne du pseudo-Shakespeare et des scripts de mesure ne sont pas un produit. C'était le but — comprendre la machine avant de s'en servir. Le module 2 commence maintenant, et il est sur mes terres : une vraie application, une API, des tests, et un système de question-réponse sur un corpus réglementaire des paiements — là où mes quinze ans de backend fintech redeviennent un avantage plutôt qu'un bagage à reconvertir.
