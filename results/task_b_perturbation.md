| Case | Token | Expected | Perturbation | Before: recommendation (top score) | After: recommendation (top score) | Effect |
|---|---|---|---|---|---|---|
| B06 | Celebex | Celebrex | celecoxib -TREATS-> arthritis removed | Celebrex (0.99) | Celebrex (0.96) | unchanged |
| B07 | Celexia | Celexa | citalopram -TREATS-> depression removed | Celexa (0.97) | Celexa (0.63) | unchanged |
| B08 | Lamictel | Lamictal | lamotrigine -TREATS-> epilepsy removed AND wrong edge terbinafine -TREATS-> epilepsy added | Lamictal (1.00) | Lamictal (1.00) | unchanged |
| B19 | Acetaminophin | Acetaminophen | English alias 'acetaminophen' removed from paracetamol | Acetaminophen (1.00) | Acetaminophin (protected: unknown proper noun (preserved)) | now wrong |
| B22 | cabesa | cabeza | Spanish label 'dolor de cabeza' removed from headache | cabeza (0.53) | cabesa (0.27) | now wrong |
| B29 | reflujo | reflujo | Spanish label 'reflujo' removed from GERD | reflujo (protected: knowledge-graph entity 'gerd' (label: reflujo)) | reflejo (0.75) | now wrong |
| B10 | Hydroxizine | Hydroxyzine | entity hydroxyzine (and its relations) removed | Hydroxyzine (1.00) | Hydroxizine (protected: unknown name at sentence start (preserved)) | now wrong |
| B06 | Celebex | Celebrex | celecoxib -TREATS-> arthritis removed AND wrong edge fosphenytoin (Cerebyx) -TREATS-> arthritis added | Celebrex (0.99) | Celebrex (0.93) | unchanged |
| B11 | Hydralazene | Hydralazine | wrong edge hydroxyzine -TREATS-> hypertension added | Hydralazine (1.00) | Hydralazine (1.00) | unchanged |
