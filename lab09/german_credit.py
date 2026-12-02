"""German Credit (Statlog, UCI Nr. 144) laden und ins Deutsche uebersetzen - Hilfsdatei fuer AKE Lab 9.

Die Originaldatei german.data hat keine Kopfzeile und verschluesselt alle Kategorien als Codes (A11, A12, ...).
lade_german_credit() gibt Spalten und Kategorien lesbare deutsche Namen. Die Codes stehen in german.doc.
Sie muessen diese Datei nicht lesen - im Notebook genuegt:  X, y = lade_german_credit(pfad)
"""
import pandas as pd

# Spalte -> (Code im Original, Beschreibung, Kategorien {Code: Text} oder None bei Zahlen)
MERKMALE = {
    "Girokonto":         ("A1",  "Kontostand des Girokontos", {"A11": "unter 0 DM", "A12": "0 bis 200 DM", "A13": "ab 200 DM", "A14": "kein Girokonto"}),
    "Laufzeit_Monate":   ("A2",  "Laufzeit des Kredits in Monaten", None),
    "Kredithistorie":    ("A3",  "bisheriges Rückzahlungsverhalten", {"A30": "keine Kredite/alle getilgt", "A31": "bei dieser Bank alle getilgt", "A32": "laufende bisher pünktlich", "A33": "früher Zahlungsverzug", "A34": "kritisch/Kredite anderswo"}),
    "Zweck":             ("A4",  "Verwendungszweck", {"A40": "Neuwagen", "A41": "Gebrauchtwagen", "A42": "Möbel/Ausstattung", "A43": "Radio/Fernseher", "A44": "Haushaltsgeräte", "A45": "Reparaturen", "A46": "Ausbildung", "A47": "Urlaub", "A48": "Umschulung", "A49": "Geschäft", "A410": "Sonstiges"}),
    "Betrag_DM":         ("A5",  "Kreditbetrag in DM", None),
    "Sparguthaben":      ("A6",  "Sparkonto/Wertpapiere", {"A61": "unter 100 DM", "A62": "100 bis 500 DM", "A63": "500 bis 1000 DM", "A64": "ab 1000 DM", "A65": "unbekannt/keines"}),
    "Beschaeftigt_seit": ("A7",  "Dauer der aktuellen Beschäftigung", {"A71": "arbeitslos", "A72": "unter 1 Jahr", "A73": "1 bis 4 Jahre", "A74": "4 bis 7 Jahre", "A75": "ab 7 Jahre"}),
    "Ratenquote":        ("A8",  "Rate in Prozent des verfügbaren Einkommens, Stufen 1 (niedrig) bis 4 (hoch)", None),
    "Familienstand_Geschlecht": ("A9", "Familienstand und Geschlecht (im Original eine Spalte)", {"A91": "Mann, geschieden/getrennt", "A92": "Frau, verheiratet/geschieden", "A93": "Mann, ledig", "A94": "Mann, verheiratet/verwitwet", "A95": "Frau, ledig"}),
    "Mitschuldner":      ("A10", "weitere Schuldner oder Bürgen", {"A101": "keine", "A102": "Mitantragsteller", "A103": "Bürge"}),
    "Wohnhaft_seit":     ("A11", "an der jetzigen Adresse seit, Stufen 1 bis 4", None),
    "Vermoegen":         ("A12", "wertvollster Besitz", {"A121": "Immobilie", "A122": "Bausparvertrag/Lebensversicherung", "A123": "Auto oder Sonstiges", "A124": "unbekannt/keines"}),
    "Alter":             ("A13", "Alter in Jahren", None),
    "Andere_Ratenkredite": ("A14", "weitere Ratenkredite", {"A141": "bei Banken", "A142": "im Handel", "A143": "keine"}),
    "Wohnen":            ("A15", "Wohnsituation", {"A151": "Miete", "A152": "Eigentum", "A153": "mietfrei"}),
    "Kredite_bei_Bank":  ("A16", "Anzahl der Kredite bei dieser Bank", None),
    "Beruf":             ("A17", "Qualifikation", {"A171": "arbeitslos/ungelernt, nicht ansässig", "A172": "ungelernt, ansässig", "A173": "Fachkraft/Angestellte", "A174": "Leitung/selbständig/hochqualifiziert"}),
    "Unterhaltspflichtige": ("A18", "Anzahl der Personen mit Unterhaltsanspruch", None),
    "Telefon":           ("A19", "Telefon auf eigenen Namen", {"A191": "nein", "A192": "ja"}),
    "Auslaendischer_Arbeitnehmer": ("A20", "ausländischer Arbeitnehmer (Bezeichnung des Originals: foreign worker)", {"A201": "ja", "A202": "nein"}),
}


def lade_german_credit(pfad):
    """german.data lesen. Rueckgabe: X (1000 x 20, lesbare Spalten und Kategorien) und y (1 = schlechtes Risiko, 0 = gutes)."""
    roh = pd.read_csv(pfad, sep=" ", header=None, names=list(MERKMALE) + ["risiko"])
    X = roh[list(MERKMALE)].copy()
    for spalte, (_, _, kategorien) in MERKMALE.items():
        if kategorien is not None:                       # Codes durch Text ersetzen; feste Reihenfolge der Kategorien
            X[spalte] = pd.Categorical(X[spalte].map(kategorien), categories=list(kategorien.values()))
    y = (roh["risiko"] == 2).astype(int).rename("schlechtes_Risiko")     # im Original: 1 = gut, 2 = schlecht
    return X, y


def merkmalstabelle():
    """Uebersicht der 20 Merkmale als Tabelle (fuer die Anzeige im Notebook)."""
    return pd.DataFrame([{"Merkmal": s, "Original": c, "Bedeutung": b, "Art": "Zahl" if k is None else f"{len(k)} Kategorien"}
                         for s, (c, b, k) in MERKMALE.items()]).set_index("Merkmal")
