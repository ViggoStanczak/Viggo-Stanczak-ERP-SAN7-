# Viggo-Stanczak-ERP-SAN7-
This repository contains all of the files required to run the prototype pipeline and its multilingual counterpart, including saved classifiers, their training scripts and the training data used. Below I will outline what each file is and how it can be used to reproduce the projects results:

DATA:
1) training_data_ORIG.csv - contains original unaltered data generated through manual annotation of 4 seperate debates in Discourse Network Analyser, exported as a csv.
2) training_data.csv - contains orginal training data and additional simulated data for rare classes and non_relevant statements
3) polish_text_hansard.txt - contains the polish debate data, tranlsated using DEEPL and saved as a .txt file

MODEL TRAINING:
1) concept_classifier_training.py - contains the training script for the SetFit relevance classifier and training script for the hybrid DistilBERT and SetFit classifier for the concept attribute.
2) agreement_classifier_training.py - contains the training script for the distilBERT model for the agreement attribute.
3) right_classifier_training.py - contains the training script for the hybrid distilBERT and SetFit classifier for the right (problem/solution) attribute.

CLASSIFICATION MODELS:
1) concept_classifier - file that contains the saved and pretrained concept attribute classification model
2) agreement_classifier - file that contains the saved and pretrained agreement attribute classification model
3) right_classifier - file that contains the saved and pretrained right (problem/solution) attribute classifier
4) setfit_relevance_classifier - file that contains the saved and pretrained relevant statement classifier
