# Stretch Custom NER Analysis

## Overview
In this assignment, I extended the spaCy NER pipeline by adding a custom EntityRuler focused on climate-related terminology. The goal was to capture entities that a general-purpose NER model often misses, such as climate events, agreements, reports, and policy terms.


## Custom Entity Labels
The following custom labels were introduced:
- CLIMATE_EVENT  
- AGREEMENT  
- REPORT  
- POLICY  
- THRESHOLD  


## Entity Count Comparison
| Pipeline | Total | AGREEMENT | CLIMATE_EVENT | POLICY | REPORT |
|----------|------:|----------:|---------------:|-------:|-------:|
| Base     | 1732  | 0         | 0              | 0      | 0      |
| Before   | 1741  | 6         | 7              | 3      | 1      |
| After    | 1740  | 0         | 5              | 3      | 0      |

The custom rules added new climate-specific entities without negatively affecting the base model outputs.


## Standard Label Evaluation
The evaluation was performed only on standard spaCy labels, since the gold dataset does not include the custom labels.

| Pipeline | TP | FP | FN | Precision | Recall | F1 |
|----------|---:|---:|---:|----------:|-------:|----:|
| Base     | 12 | 1243 | 57 | 0.010 | 0.174 | 0.018 |
| Before   | 12 | 1236 | 57 | 0.010 | 0.174 | 0.018 |
| After    | 12 | 1243 | 57 | 0.010 | 0.174 | 0.018 |

### Note
The scores did not change because the custom labels (such as CLIMATE_EVENT and POLICY) are not included in the gold dataset.  
Therefore, the numerical evaluation does not reflect the actual improvement.


## Before vs After Behavior
- Before NER
  - Gives priority to custom rules  
  - Captures more climate-specific entities  
  - Better for domain coverage  

- After NER
  - Preserves base model predictions  
  - Detects fewer custom entities  
Overall, placing the EntityRuler **before NER** produced better results for this task.


## Qualitative Examples
The system successfully identified several important climate-related entities:
- "Paris Agreement" → AGREEMENT  
- "COP28", "COP26", "COP27" → CLIMATE_EVENT  
- "NDCs" → POLICY  
- "net-zero target" → POLICY  
- "Sixth Assessment Report" → REPORT  
These are meaningful domain-specific entities that the base model does not reliably detect.


## Reflection
The custom EntityRuler improved the model by adding domain-specific knowledge without negatively affecting the base predictions.
The rules were designed to be precise to reduce false positives. For example, matching "Paris Agreement" instead of "Paris" avoids incorrectly labeling locations as agreements.
Although the evaluation metrics did not improve, the qualitative results clearly show better recognition of climate-related entities.
This highlights an important insight:  
In domain-specific NLP tasks, qualitative improvements can be more informative than raw evaluation metrics.