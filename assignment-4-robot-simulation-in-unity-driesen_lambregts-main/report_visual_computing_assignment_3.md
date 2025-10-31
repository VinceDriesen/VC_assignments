---
title: Report Visual Computing
author: Vince Driesen, Robin Lambregts
---



# Visual Computing Report

## Introduction
Voor onze aanpak, hebben wij besloten om i.p.v. 1 blokje, twee kleuren blokjes te gebruiken. Dit voor een extra uitdaging, omdat de robot nu ook moet kunnen bepalen welke kleur het blokje is dat opgepakt moet worden. De verschillende kleuren blokjes worden nu gesorteerd, waarbij de rode blokjes links komen en de witte rechts.

Verder hebben we nog een start scherm toegevoegd, waar de gebruiker het aantal blokjes kan kiezen die hij of zij wil sorteren. 
<src>![Start Screen](Images/startScherm.png)</src>

Voor het einde zal er een tekst in beeld komen, als één van de twee bakken vol is, dan zal de robot stoppen en een rode tekst kleur in beeld komen, om te laten zien dat de robot niet verder kan met sorteren.
<src>![Eind Screen](Images/eindScherm.png)</src>
<src>![Bak vol](Images/bakIsVol.png)</src>


## File Structure
We hebben gebruik gemaakt van 2 verschillende script files:
- `GemeManager.cs`: Dit is waar alles start, dus de start functie die begint bij het klikken van de start knop. Ook wordt hierna de robotcontroller gestart.
- `RobotController.cs`: Dit is waar de robotcontroller zit, die de robot aanstuurt en de bewegingen van de robot afhandelt. We maken hier gebruik van een finite state machine om de verschillende states van de robot af the handelen.



## Robot Movement
De robotArm heeft een Hierarchie die het maakt dat deze volledig steunt op de middelbaar van stelling 2. Binnen de robot is de hierarchie zo opgebouwd dat elk stuk vastzit aan een stuk waar het aan geconnecteerd is/op kan bewegen. De X, Y en Z bewegingen worden apart afgehandeld. Ten eerste de X beweging, dan de Z om recht boven het blokje terecht te komen, en ten slotte de Y beweging om het blokje op te pakken. De hoogte die de Y arm moet afleggen wordt berekend uit de hoogte van het zuiger element aan het uiteinde van deze staaf tegenover de hoogte van het blokje dat gevonden is.

De robot functionaliteit is opgedeeld in een finite state machine om overzichtelijkheid te bewaren. Alle beweging functionaliteit gebeurt door 1 functie waar je de richting (X, Y of Z) moet ingeven met de target value.

## Environment
We hebben een achtergrond environment gemaakt, om het er niet te saai uit te laten zien. Voor de volledige constructie hebben we een paar materials gebruikt, voor alles een kleur te geven. 

De blokjes zijn een prefab die we hebben gemaakt, zodat we deze makkelijk kunnen hergebruiken. 

