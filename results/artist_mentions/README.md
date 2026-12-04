# Artist names in comments

How many comments mention their own artist's capitalized AUTHOR name (whole word,
ignoring case and accents). This is a lower bound; see audit_artist_mentions.py.

| Split | Comments | Checkable | Mention artist | % of checkable | Within 77 tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| official_train | 19244 | 18328 | 11127 | 60.7% | 9353 |
| official_val | 1069 | 1004 | 624 | 62.2% | 519 |
| official_test | 1069 | 1001 | 610 | 60.9% | 519 |
| artist_disjoint_train | 16708 | 16252 | 9976 | 61.4% | 8383 |
| artist_disjoint_val | 2089 | 2007 | 1229 | 61.2% | 1027 |
| artist_disjoint_test | 2089 | 2074 | 1156 | 55.7% | 981 |
