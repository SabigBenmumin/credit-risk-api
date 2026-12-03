# Credit risk api
**Motivation for this project** is project for polish my self in ML field
**goal** create **credit-risk-api** service that estimation about credit risk
**tools**
- pandas
- scikit-learn
- Podman/Docker
- Kubernetes
- CI/CD

# project structure (plan)
```
credit-risk-api/
├── src/credit_risk/
│   ├── data.py          # load + clean
│   ├── features.py      # feature engineering
│   ├── train.py         # pipeline + CV + save model
│   └── api/
│       ├── main.py
│       └── schemas.py
├── tests/
├── notebooks/01_eda.ipynb
├── models/
├── reports/
├── Containerfile
├── k8s/
├── .github/workflows/
├── PROGRESS.md
└── README.md
```

# Setup
> first on you need to clone this project
```Powershell
git clone https://github.com/SabigBenmumin/credit-risk-api.git
```

1. install uv for windows
```Powershell or cmd
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh | iex"
```

2. sync or install venv from **pyproject.toml**
for me use python 3.14.7 i would to pin python version
```Powershell
uv python pin 3.14.7
```
sync
```Powershell
uv sync
```