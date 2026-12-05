# ARCIS V1 · Résultats des deux expériences complémentaires

## Récupération exacte à nombre d’images identique

Le CID et les descripteurs Guo–Ping archivés reproduisent les 840 lignes P4, y compris les empreintes de descripteurs, les comptes de segments et les résultats message par message. Le nouveau comparateur ajoute un Reed–Solomon raccourci sur GF(256) aux octets AES-GCM. Un symbole occupe une image du CID. Le récepteur utilise les décisions du décodeur à centroïdes, puis accepte la restitution complète uniquement après authentification. Les mêmes représentants peuvent être réutilisés pour plusieurs occurrences d’un symbole. La transformation déterministe du représentant est calculée une seule fois dans P4, et son résultat est réutilisé pour ces occurrences.

Les plans fixes (symboles émis, symboles utiles) sont (205, 24), (167, 24) + (168, 24), et (193, 27) + (193, 27) + (194, 26). Il s’agit d’un comparateur externe déterminé, sans prétention d’optimalité. Cette extension intervient après l’examen de P4, avec les mêmes messages et conditions. Toute validation sur un nouveau corpus reste une expérience distincte.

| Charge | Images par méthode | ARCIS P4 | Guo–Ping AES-GCM P4 | Guo–Ping AES-GCM + RS |
|---|---:|---:|---:|---:|
| 8 octets | 205 | 679/700 | 39/140 | 90/140 |
| 32 octets | 335 | 665/700 | 26/140 | 90/140 |
| 64 octets | 580 | 661/700 | 18/140 | 90/140 |
| Total | — | 2 005/2 100 | 83/420 | 270/420 |

La variante RS récupère tous les messages dans neuf conditions, y compris le bruit gaussien fort et la rotation à 8°. Elle ne récupère aucun message dans les cinq autres conditions, soit les trois recadrages, la rotation à 13° et le recadrage suivi de JPEG. Les 2 100 observations ARCIS couvrent 420 clés communes sur cinq banques. L’analyse appariée moyenne les banques par clé sans dupliquer les observations de Guo–Ping. Les comptes portent sur des occurrences d’images et les fichiers CSV donnent aussi le nombre d’images distinctes. Le nombre d’images est identique. Les poids des fichiers varient et le cadrage du comparateur Guo–Ping reste hors de cette comparaison.

## Observateur avec cadrage applicatif capturé

Les 150 émissions ARCIS gelées et 300 séquences témoins sont transférées sur des sockets locaux, reçues et vérifiées avec le sérialiseur et le parseur ARCIS. Chaque capture est enregistrée par son empreinte et ses comptes d’octets. Le critère de test tient hors apprentissage quatre identifiants de message par taille dans chaque banque, soit 20 paires par taille et par contraste. Les banques et témoins partagent le corpus VOC. Les contrôles principaux sont des pseudo-albums d’un thème VOC ordonnés par identifiant. Le tirage uniforme est un contrôle de sensibilité. Les deux témoins utilisent le même format de trame qu’ARCIS.

| Témoin et variables | 8 octets | 32 octets | 64 octets |
|---|---:|---:|---:|
| Thématique, images et ordre | 1,000 | 1,000 | 1,000 |
| Thématique, en-têtes et tailles | 0,735 | 0,713 | 0,683 |
| Thématique, combiné | 1,000 | 1,000 | 1,000 |
| Uniforme, images et ordre | 0,975 | 0,983 | 1,000 |
| Uniforme, en-têtes et tailles | 0,665 | 0,470 | 0,540 |
| Uniforme, combiné | 0,970 | 0,983 | 1,000 |

Le témoin thématique est très facilement séparable dans ce protocole. Les AUC ne quantifient donc que la séparation des contrôles construits ici. Les champs et tailles ne sont pas isolés causalement des choix d’images. L’augmentation de performance par ajout des variables de cadrage n’apparaît pas dans ces observations. Les variations de réseau et des sessions bénignes générées par des utilisateurs restent hors de l’expérience.

Les AUC, les scores et leurs plages descriptives appariées figurent dans les fichiers 05 à 08. Les sources et règles de reproduction figurent dans l’archive d’entrées du notebook.
