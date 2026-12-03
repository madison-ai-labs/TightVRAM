# MTP-Gleichheit: Text-Diff je Prompt

Erste abweichende Zeichenposition in reasoning+content (— = identisch), Länge in Zeichen.

| Prompt | think | len w1 | w1 vs w1b | w1 vs w8 | Ähnlichkeit w1/w8 |
|---|---|---|---|---|---|
| py-lru | False | 1452 | 140 | — | 1.000 |
| rust-err | False | 862 | 52 | 52 | 0.135 |

<details><summary>rust-err: Stelle 52</summary>

```
w1: ⏎---⏎`anyhow` ist eine Bibliothek, die sich primär an Anwendungsprogramme richtet und es Entwicklern ermöglicht, Fehler einfach als `Result<T, anyhow::Error>` zu behandeln,
w8: ⏎---⏎`anyhow` ist eine Bibliothek, die sich primär auf die einfache Handhabung von Fehlern in Anwendungscode konzentriert, indem sie dynamisch typisierte Fehlerketten mit a
```
</details>
| sql | False | 1423 | 383 | 458 | 0.868 |

<details><summary>sql: Stelle 458</summary>

```
w1: ELECT⏎        kunde_id,⏎        DATE_FORMAT(datum, '%Y-%m') AS monat,  -- Format: YYYY-MM⏎        SUM(betrag) AS gesamtumsatz⏎    FROM orders⏎    GROUP BY kunde_id, DATE_FORMAT(datum, '%Y-%m')⏎),⏎rank
w8: ELECT⏎        kunde_id,⏎        DATE_FORMAT(datum, '%Y-%m') AS monat,  -- Formatierung des Monats (anpassbar je nach DB)⏎        SUM(betrag) AS gesamtumsatz⏎    FROM orders⏎    GROUP BY kunde_id, DATE
```
</details>
| bash | False | 403 | 5 | — | 1.000 |
| mathe | False | 960 | 121 | 121 | 0.763 |

<details><summary>mathe: Stelle 121</summary>

```
w1: er Zahl 360 zu bestimmen, gehen wir schrittweise vor. Die effizienteste Methode ist die **Primfaktorzerlegung**.⏎⏎### Schritt 1: Primfaktorzerlegung von 360⏎⏎Wir zerlegen 360 in ihre Primfaktoren:⏎⏎1.
w8: er Zahl 360 zu bestimmen, gehen wir schrittweise vor. Die effizienteste Methode besteht darin, die Primfaktorzerlegung der Zahl zu erstellen und dann eine spezifische Formel anzuwenden.⏎⏎### Schritt 1
```
</details>
| json | False | 219 | 128 | — | 1.000 |
| review | False | 1304 | 47 | 142 | 0.722 |

<details><summary>review: Stelle 142</summary>

```
w1: d der **Logik der Bedingung**.⏎⏎### Analyse des Codes:⏎```python⏎def mittel(xs):⏎    return sum(xs) / len(xs) if xs else sum(xs) / 1⏎```⏎⏎Dies ist eine **ternäre Bedingung** (if-else-Ausdruck) in Pyth
w8: d der **Logik der Bedingung**.⏎⏎### Analyse des Codes:⏎```python⏎def mittel(xs): return sum(xs) / len(xs) if xs else sum(xs) / 1.⏎```⏎⏎Dies ist eine **ternäre Bedingung** (if-else-Ausdruck) in Python.
```
</details>
| en-long | False | 1935 | 78 | 78 | 0.394 |

<details><summary>en-long: Stelle 78</summary>

```
w1: ⏎---⏎A Write-Ahead Log (WAL) ensures database durability by guaranteeing that changes are permanently recorded before they are applied to the main data files. This mechanism protects against data lo
w8: ⏎---⏎A Write-Ahead Log (WAL) ensures database durability by guaranteeing that data changes are permanently recorded before they are applied to the main database files. This mechanism protects agains
```
</details>
| think-algo | True | 5387 | 666 | 534 | 0.315 |

<details><summary>think-algo: Stelle 534</summary>

```
w1:     *   *Definition:* A subsequence is derived by deleting zero or more elements without changing the order. "Strictly increasing" means $A[i_1] < A[i_2] < \dots < A[i_k]$ where $i_1 < i_2 < \dots < i
w8:     *   *Definition:* A subsequence is derived by deleting zero or more elements. "Strictly increasing" means $A[i_1] < A[i_2] < \dots < A[i_k]$ where $i_1 < i_2 < \dots < i_k$.⏎    *   *Complexity:* 
```
</details>
| think-puzzle | True | 3761 | 214 | 480 | 0.275 |

<details><summary>think-puzzle: Stelle 480</summary>

```
w1: rmine the exact mapping (which switch controls which lamp)⏎⏎2.  **Identify Core Puzzle:**⏎   This is a well-known lateral thinking puzzle. The standard solution involves using more than just the visua
w8: rmine the exact mapping (which switch controls which lamp)⏎⏎2.  **Identify Core Concept:**⏎   - This is a well-known lateral thinking puzzle.⏎   - The trick involves using more than just the visual st
```
</details>
