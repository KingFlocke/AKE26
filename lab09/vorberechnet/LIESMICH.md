# Vorberechnete Erklärungen (AKE Lab 9)

`erklaerungen.npz` enthält für die zehn Bilder des Labs, was der Referenzlauf mit dem Trägermodell `traeger_v1` berechnet hat: die zugeschnittenen Bilder (unverändert; die ersten acht auch mit dem Drift aus Lab 8: Helligkeit × 1,6 · Gaussian Blur 5 Pixel, σ = 1,5 · JPEG-Qualität 20), die fünf Softmax-Wahrscheinlichkeiten, die Grad-CAM-Karten (`layer4[-1]`, vorhergesagte Klasse) und die SHAP-Werte des GradientExplainer (50 Hintergrundbilder aus den Trainingsdaten, `nsamples=200`, über die Farbkanäle summiert).

`traeger_v1.yaml` ist die Beschreibung des Referenzmodells (Architektur, Daten, Kennzahlen) – das Notebook liest sie für die Model Card, wenn auf Ihrem Rechner kein Trägermodell liegt.

Das Notebook lädt die Datei in Aufgabe 3 immer und in Aufgabe 2.3 dann, wenn `models/traeger_v1.pt` fehlt.
