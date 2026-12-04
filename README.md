# Quant Finance Notebooks

Small, self-contained studies on real market data. Each project asks one question, sources and cleans the data, tests its own assumptions, and states its limitations.

| Project | Question | Key result |
|---|---|---|
| [**TED Spread After LIBOR**](ted-spread/) | Can the TED spread — a classic banking-stress gauge — be rebuilt after LIBOR's discontinuation? | 40-year spread rebuilt by splicing AMERIBOR onto reconstructed LIBOR; substitute validated on overlap (corr 0.92, mean gap −1 bp) and still flags the 2023 SVB failure (+58 bp) |
| [**Measuring and Forecasting Volatility**](vix-measurement-forecasting/) | Can India VIX be rebuilt from NSE's own data, and can next-day VIX moves be predicted with machine learning (Bai & Cai, 2025)? | India VIX rebuilt within 0.13 pts daily and 0.17 pts live; Bai & Cai's accuracy reproduced from free data (decision tree 57.5% vs 58.2%), but the edge mostly disappears on a tradable VIX ETF |

## Structure

Each project lives in its own folder:

```
<project>/
├── README.md        question, findings, method, limitations
├── <project>.ipynb  full analysis, executed with outputs
├── images/          charts used in the README
└── data/            not committed — see data/README.md for sources
```

Larger projects use Python scripts instead of a single notebook. They also include a written report in `report/` and the outputs of the reported run in `results/`. Each project README explains how to reproduce it.

## Setup

```bash
pip install -r requirements.txt
jupyter notebook
```

For script-based projects, run from the project folder as described in its README (for example, `python run_all.py --fast`).
