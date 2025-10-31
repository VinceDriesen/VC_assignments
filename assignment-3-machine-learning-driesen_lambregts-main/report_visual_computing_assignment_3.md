---
title: Report Visual Computing
author: Vince Driesen, Robin Lambregts
---



# Visual Computing Report

## File Structure

Voor het maken van het neural network hebben we dit gesplitst in verschillende files:
- `src/train_model.py`: dit is de belangrijkste file voor het maken van het neural network. Dit bestaat uit het trainen van het model, splitsen van data...
- `src/test_model.py`: dit is een simpele file, dit veel gebaseerd is op dataset maken. Het zal een camera openen, en per tijd testen op het gemaakte model als het pose a of pose b is.
- `utils/data_augmentation.py`: dit is de file voor het maken van de data augmentation zoals de naam zegt.
- `utils/dataset_functions.py`: dit is de file die de dataset maakt.
- `main.py`: dit is het main script, waar de verschillende functies in geroepen worden. Dit heeft drie constanten, die bepaald welke functies uitgevoerd gaan worden.

## Train model
Het trainen van de model bestaat uit een paar verschillende functies.
- build_cnn_model_v#: is de functie die het model effectief gaan builden.
- train_model: hierin wordt de data gefit in het model
- plot_training_history: dit plot de accuracy en loss per epoch
- evaluate_model: simpele acc test voor de gesplitste test data
- training: de file de aangeroepen wordt door main, hierin gebeurd de basis logica zoals splitten van de data.

### Data manipulatie
Aanvankelijk is gestart met een relatief beperkte dataset, bestaande uit 100 afbeeldingen voor 'pose A' en 100 voor 'pose B', wat resulteerde in een totaal van 200 trainingsafbeeldingen. Met deze dataset werden echter significant slechte prestaties waargenomen. Het model bleek zeer gevoelig voor kleine variaties in de omstandigheden waaronder de foto's waren genomen, zoals subtiele verschillen in belichting, lichaamshouding of kleding. Zelfs geringe afwijkingen leidden tot onbetrouwbare voorspellingen.

Om dit probleem van beperkte data aan te pakken, is vervolgens data augmentatie geïmplementeerd. De initiële pogingen met data augmentatie leverden echter nieuwe uitdagingen op. Wanneer de augmentatiefactoren (zoals rotatie, zoom, etc.) te agressief werden ingesteld, degradeerde de modelprestatie aanzienlijk, waarbij de voorspellingen vaak rond de 50% uitkwamen, wat duidde op een gebrek aan effectief leren. Het aanpassen en verkleinen van de augmentatiefactoren verbeterde de situatie enigszins, maar loste het onderliggende probleem van de beperkte variatie in de oorspronkelijke dataset niet volledig op.

Uiteindelijk bleek de meest effectieve oplossing niet het manipuleren van de bestaande data via augmentatie, maar het significant uitbreiden van de dataset met meer realistische afbeeldingen. Door simpelweg meer foto's te maken onder diverse omstandigheden (variërende locaties, houdingen, kleding, belichting, etc.), verbeterde de modelprestatie aanzienlijk en werd het model robuuster.

Op basis van deze ervaring kan worden geconcludeerd dat, hoewel data augmentatie een nuttige techniek kan zijn om de dataset kunstmatig te vergroten en de robuustheid te verbeteren, het geen volledige vervanging is voor een voldoende grote en gevarieerde dataset uit de werkelijke wereld. De kwaliteit en variëteit van de trainingsdata blijven de meest cruciale factor voor het ontwikkelen van een goed generaliserend machine learning model.

### Bouwen van het CNN
Voor het maken en testen van de CNN is er gebruik gemaakt van 6 verschillende modelarchitecturen. Dit zijn de build_cnn_model_v1 functie en 5 variaties daarop (build_cnn_model_v2 tot en met build_cnn_model_v6). Elke variatie probeert een iets andere aanpak voor het bouwen van het neuraal netwerk:

- Origineel Model (build_cnn_model_v1): Dit is het basis CNN-model, vergelijkbaar met het eerste ontwerp.
- Variatie 1 (build_cnn_model_v2): Dit model is dieper en breder dan het origineel; het heeft meer filters in latere lagen en een extra convolutie- en poolinglaag.
- Variatie 2 (build_cnn_model_v3): Dit model voegt Batch Normalisatie na elke convolutielaag en Dropout na de eerste Dense laag toe. Dit zijn regularisatietechnieken om overfitting te verminderen.
- Variatie 3 (build_cnn_model_v4): Dit model maakt gebruik van Leaky ReLU als activatiefunctie in de convolutielagen en gebruikt Global Average Pooling in plaats van Flatten.
- Variatie 4 (build_cnn_model_v5): Dit model gebruikt grotere filters (5x5) in de eerste convolutielaag, in plaats van de standaard 3x3 filters.
- Variatie 5 (build_cnn_model_v6): Dit is een gecombineerde variatie die elementen bevat zoals meer filters, Batch Normalisatie, Leaky ReLU en Dropout op meerdere plaatsen in het netwerk.

Door deze verschillende variaties te testen, kunnen we bepalen welke architectuur het beste presteert op de validatie- en testdata.

Echter blijkt de orginele nog altijd het beste te zijn, zo is te zien in de tabel hieronder:

--- Model Comparison Results ---
| Model                |   Final Validation Accuracy |   Test Accuracy |   Test Loss |
|:---------------------|----------------------------:|----------------:|------------:|
| Original             |                    1        |        1        |  0.00154895 |
| V2_More_Filters      |                    1        |        1        |  0.00272058 |
| V3_BatchNorm_Dropout |                    1        |        0.988506 |  0.022133   |
| V5_Larger_Filters    |                    1        |        1        |  0.00593684 |
| V4_LeakyReLU_GAP     |                    0.917197 |        0.896552 |  0.236455   |
| V6_Combined          |                    0.656051 |        0.643678 |  1.03677    |

| Afbeelding Plot Training History Original CNN |
| :------------------------------------------: |
| <img src="./output/images/plot_result.png" width="600px"> |

De afbeelding van plot training history laat niet direct overfitting of underfitting zien, wat ook zeker goed aangeeft dat het orginele model zeker werkt.


## Test model
Voor het model te testen, hebben we dit gedaan met live feed. We hebben eerst wel alle data gesplitst in train/test/validate. Echter om nog dieper te testen leek dit ons makkelijker. De fotos hieronder laten zien hoe dit eruit ziet. 
| Afbeelding Pose A                                   | Afbeelding Pose B                                   |
|:----------------------------------------------------|:----------------------------------------------------|
| <img src="./output/images/pose_a.png" width="300px"> | <img src="./output/images/pose_b.png" width="300px"> |


## Transfer Learning
Voor deze methode te testen is er eerst gebruik gemaakt van een kleinere dataset van 100 foto's per pose. Aangezien hierbij de verwachtingen waren dat het voorgebakken model namelijk MobileNetV2's "functional_71" een betere initiële training zou hebben met zijn voorsprong. Toch bleek dat hierbij de originele effectiever was.
Bij het testen met een grotere dataset (1000+ fotos) bleek de originele nog steeds beter te presteren dan de rest.

BASE MODEL TRAINABLE = FALSE
ACTIVATION FUNCTION = RELU
INPUT = BASE MODEL MOBILENETV2
--- Model Comparison Results ---
| Model                        |   Final Validation Accuracy |   Test Accuracy |   Test Loss |
|:-----------------------------|----------------------------:|----------------:|------------:|
| V2_More_Filters              |                    1        |        0.991667 |  0.0215328  |
| V6_Combined                  |                    0.99537  |        1        |  0.0182486  |
| Original                     |                    0.976852 |        1        |  0.00386884 |
| V5_Larger_Filters            |                    0.972222 |        0.975    |  0.0468672  |
| V4_LeakyReLU_GAP             |                    0.953704 |        0.975    |  0.0799631  |
| V3_BatchNorm_Dropout         |                    0.865741 |        0.891667 |  0.465845   |
| TransferLearning_MobileNetV2 |                    0.569444 |        0.666667 |  0.614158   |

Uit de resultaten blijkt zelfs dat de transferLearning vrij veel slechter presteerd dan andere modellen. 
Door de base model van transfer learning te gebruiken is het model zeer gevoelig aan overfitting wat voor een relatief kleine dataset snel voor problemen zorgt. 

BASE MODEL TRAINABLE = TRUE
--- Model Comparison Results ---
| Model                        |   Final Validation Accuracy |   Test Accuracy |   Test Loss |
|:-----------------------------|----------------------------:|----------------:|------------:|
| Original                     |                    1        |        1        |  0.00213599 |
| V5_Larger_Filters            |                    1        |        1        |  0.00370433 |
| V2_More_Filters              |                    0.99537  |        0.991667 |  0.0167916  |
| V3_BatchNorm_Dropout         |                    0.99537  |        0.975    |  0.0980188  |
| V6_Combined                  |                    0.972222 |        0.966667 |  0.116133   |
| V4_LeakyReLU_GAP             |                    0.939815 |        0.891667 |  0.21436    |
| TransferLearning_MobileNetV2 |                    0.699074 |        0.7      |  0.559114   |

ACTIVATION FUNCTION SIGMOID ipv RELU
--- Model Comparison Results ---
| Model                        |   Final Validation Accuracy |   Test Accuracy |   Test Loss |
|:-----------------------------|----------------------------:|----------------:|------------:|
| Original                     |                    1        |        1        | 0.000101568 |
| V2_More_Filters              |                    1        |        1        | 0.000229919 |
| V5_Larger_Filters            |                    1        |        1        | 0.000248021 |
| V6_Combined                  |                    1        |        0.991667 | 0.0149864   |
| V3_BatchNorm_Dropout         |                    0.976852 |        0.991667 | 0.0186543   |
| V4_LeakyReLU_GAP             |                    0.939815 |        0.925    | 0.157187    |
| TransferLearning_MobileNetV2 |                    0.865741 |        0.891667 | 0.29908     |

OUTPUT ALS INPUT GEBRUIKEN:
--- Model Comparison Results ---
| Model                        |   Final Validation Accuracy |   Test Accuracy |   Test Loss |
|:-----------------------------|----------------------------:|----------------:|------------:|
| Original                     |                    1        |        1        | 0.000651146 |
| V2_More_Filters              |                    1        |        1        | 0.00043585  |
| V5_Larger_Filters            |                    1        |        0.991667 | 0.0225507   |
| V4_LeakyReLU_GAP             |                    0.930556 |        0.966667 | 0.128449    |
| V3_BatchNorm_Dropout         |                    0.875    |        0.875    | 0.886393    |
| TransferLearning_MobileNetV2 |                    0.828704 |        0.891667 | 0.302761    |
| V6_Combined                  |                    0.768519 |        0.758333 | 0.622719    |

Transfer learning met MobileNetV2 presteerde in dit experiment aanzienlijk slechter dan de zelfontworpen CNN-modellen, ongeacht de grootte van de dataset of de aanpassingen aan het transfer learning-model zelf. Alleen het TL-model werd telkens aangepast (zoals het trainable maken van de base layers, het gebruik van sigmoid i.p.v. ReLU en het toepassen van output-als-input), terwijl de andere modellen ongewijzigd bleven. Ondanks deze optimalisaties wist het transfer learning-model niet te concurreren met de originele CNN, die in alle scenario’s de hoogste nauwkeurigheid en de laagste verlieswaarden behaalde. 
Onafhankelijk kunnen we wel besluiten dat:
    - Het basismodel trainable maken er voor zorgt dat dit model zich meer kan richten naar een nodig model voor deze implementatie, door overfitting tegen te gaan en het basismodel ook te trainen met de input data.
    - De sigmoid activation function beter geschikt is voor deze implementatie aangezien er sprake is van binaire classificatie.
    - Het getrainde model als nieuw basismodel te gebruiken en hier nieuwe training op toe te passen een positieve invloed heeft op de resultaten aangezien het basismodel hier dan steeds meer getrained wordt op de input data en dus ook overfitting tegenwerkt.

## Google Colab
Tijdens het trainen van de models downscalen we alle images met een factor van 10, waarbij ze een resolutie van (64x48) krijgen, omdat het trainen anders veel te lang duurt. Echter heb ik ook geprobeerd zonder downscaling met Google Colab, en hierbij kwam ik ongeveer dezelfde resultaten uit. Echter is de V6 versie met combined wel gestegen in accuracy, blijft de orginele versie vnog altijd veel beter. Ook is heel goed te zien dat de Transfer learning model niet goed presteerde. Dit kan verschillende redenen hebben, maar waarschijnlijk is dit door overfitting. Deze test resultaten zijn voor ongeveer 1000 images. 

--- Model Comparison Results ---
| Model                        |   Final Validation Accuracy |   Test Accuracy |   Test Loss |
|:-----------------------------|----------------------------:|----------------:|------------:|
| Original                     |                    1        |        1        |  0.00812506 |
| V3_BatchNorm_Dropout         |                    0.993631 |        1        |  0.0242534  |
| V2_More_Filters              |                    0.987261 |        0.977012 |  0.0559114  |
| V5_Larger_Filters            |                    0.987261 |        0.988506 |  0.0343115  |
| V6_Combined                  |                    0.866242 |        0.885057 |  0.222576   |
| V4_LeakyReLU_GAP             |                    0.573248 |        0.632184 |  0.65901    |
| TransferLearning_MobileNetV2 |                    0.522293 |        0.643678 |  0.799707   |

Ook heb ik hetzelfde gedaan voor 50 images voor beide poses. 
Hierop is te zien dat de models met More filters en larger filters alsook de leaky relu veel beter scoren dan de orginial. Ookal weet ik niet direct als die volledig 100% accuraat is, is dit wel het resultaat dat we krijgen. Voor V3, V6 krijgen we 50%, hierbij werkt de classifictie dan niet, en classificeert hij altijd als 1 pose, waarbij je dan 50% krijgt. Echter zie je hierwel dat de TranfserLearning veel hoger scoort dan met veel images. Dit zou dus het voordeel moeten zijn van transfer learning, dat je minder images nodig hebt. Echter blijft de orginal en de 3 andere wel nog een beter resultaat op leveren. Echter kan de transfer learning wel beter presteren bij verandering van de omgeving. Ookal is dit niet direct getest, zou deze beter moeten zijn, aangezien de orginal dan wel niet meer werkt, behalve als je de omgeving ook in de training data hebt zitten.


--- Model Comparison Results ---
| Model                        |   Final Validation Accuracy |   Test Accuracy |   Test Loss |
|:-----------------------------|----------------------------:|----------------:|------------:|
| V2_More_Filters              |                    1        |             1   |  0.0022882  |
| V5_Larger_Filters            |                    1        |             1   |  0.00378061 |
| V4_LeakyReLU_GAP             |                    1        |             1   |  0.435699   |
| Original                     |                    0.944444 |             1   |  0.00124201 |
| TransferLearning_MobileNetV2 |                    0.777778 |             0.8 |  0.544587   |
| V3_BatchNorm_Dropout         |                    0.5      |             0.5 |  0.743473   |
| V6_Combined                  |                    0.5      |             0.5 |  0.618366   |


## Dino Game
Door de space bar via pyautogui te linken aan pose_a kan de dino game van google gespeeld worden met gebaren via de camera. Telkens als pose_a gedetecteerd wordt springt de dino (met wel kleine delay). Hierna is pose_c ook toegevoegd zodat de dataset met 3 poses gemaakt moet worden. Door met deze dataset te trainen kunnen 3 commandos worden toegevoegd, in dit geval is dat pijltje omhoog, links en rechts. Met deze commandos kunnen verschillende andere spellen gespeeld worden zoals "vuurjongen en watermeisje" gebruikmakende van gebaren waargenomen op de webcam.
| Afbeelding Pose A                                   | Afbeelding Pose B                                   | Afbeelding Pose C                                   |
|:----------------------------------------------------|:----------------------------------------------------|:----------------------------------------------------|
| <img src="./output/images_extra/pose_a.png" width="300px"> | <img src="./output/images_extra/pose_b.png" width="300px"> | <img src="./output/images_extra/pose_c.png" width="300px"> |
