# Progress

| M<n> | date | commit sha | pass/fail | max hint | weaknesses found |
|---|---|---|---|---|---|
| M0 | 2026-12-04 | dadcc4e | pass✅ | 0 | did not commit uv.lock / .python-version at first (the pins weren't actually in the repo yet); confused the module name `credit-risk` (hyphen) with `credit_risk`; uv install URL in README is wrong|

| M1 | 2026-12-05 | 526925c | pass✅ | 0 | header fixed by hand in Excel at first, so preprocessing could not be reproduced from code; test expected values come from files built by the same logic (circular); test paths are Windows-only (fix in M6); clean_edu/clean_married not yet called or tested; LIMIT_BAL read as income in the EDA summary |
