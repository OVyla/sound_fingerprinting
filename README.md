# Music Fingerprint Compression: How Small Can a Fingerprint Be?

**Autor:** Oriol Vilà i Sànchez (70099737)  
**Institució:** Faculty of Computer and Information Science – University of Ljubljana  
**Assignatura:** Computer-based sound production lab  

---

## 🎯 Descripció del Projecte

Aquest projecte investiga el compromís (*trade-off*) entre la **mida de memòria de l'índex de fingerprints** i el **rendiment d'identificació d'àudio**, avaluant fins a quin punt es poden comprimir les representacions mantenint la precisió en entorns amb soroll.

El sistema base implementa l'algorisme de referència d'Avery Wang (Shazam, 2003) i compara tres estratègies de compressió:
1. **Quantització de freqüència més grollera:** Reducció de bits de freqüència per analitzar l'efecte de les col·lisions de hash.
2. **Menor densitat de pics i fan-out ($F$):** Restricció del nombre de parelles per reduir la longitud de les posting lists.
3. **Emmagatzematge en arrays contigus:** Substitució del diccionari de Python per estructures planes de NumPy per reduir l'overhead de punters en memòria.

Documentació de referència: [`documents/70099737_Oriol_Vilà.pdf`](file:///home/oriol/Documents/Computer_based_sound_production_lab/sound_fingerprinting/documents/70099737_Oriol_Vilà.pdf).

---

## 📂 Estructura del Repositori

```text
sound_fingerprinting/
├── AGENTS.md                 # Normes de tutoria didàctica per als agents IA
├── README.md                 # Documentació del projecte
├── requirements.txt          # Llibreries necessàries
├── .gitignore                # Fitxers ignorats per git
├── .venv/                    # Entorn virtual de Python
├── code/                     # Tots els scripts de Python del projecte
│   ├── main.py               # Script principal per provar el pipeline
│   ├── audio.py              # Càrrega d'àudio, resampleig a 8kHz, talls i soroll
│   ├── constellation.py      # Espectrograma i extracció de pics 2D
│   ├── hashing.py            # Parelles de pics i empaquetament de hash de Wang
│   ├── index.py              # Índex invertit estàndard (hash -> cançó, temps)
│   ├── matcher.py            # Identificació per coherència temporal (histograma dt)
│   ├── compression_strategies.py # Estratègies de compressió
│   └── evaluation.py         # Mètriques d'avaluació i gràfiques
├── documents/
│   └── 70099737_Oriol_Vilà.pdf
├── data/                     # Cançons d'àudio i fragments
└── output/                   # Gràfiques i resultats generats
```

---

## 🚀 Instal·lació i Execució

Amb l'entorn virtual activat:

```bash
# Activar l'entorn virtual
source .venv/bin/activate

# Executar el programa principal
python code/main.py
```

