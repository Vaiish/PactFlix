# Release intervals v1

[Manual workflow](https://github.com/Vaiish/PactFlix/actions/workflows/release-study.yml) · [Current state](state.json)

Use main. Run propose with an empty reference. GPT-4.1 mini selects the only registered test or abstains. Only this step uses an API call. The model gets a fixed retrospective brief and returns an enum. No generated code runs. Abstention ends this study.

1. Review the proposal. To approve the run, choose backtest and enter the proposal run ID as reference. Otherwise leave it pending.
2. Review the resulting metrics. Choose accept or reject and enter the backtest run ID. Acceptance archives the exact study and rule as experiments/versions/release-v1.json. This records a research decision even if inconclusive. It never activates a model or changes the original test.

GitHub repository writers can dispatch. Each stage requires a fresh dispatch. Duplicate, stale and out-of-order transitions fail. The same writer may make both decisions. The dashboard reads state.json from main and may lag the commit.

## Fixed before execution

Six retrospectively selected release dates in forecast/releases.csv. Count each Sunday once if the announcement was documented by the Sunday two weeks earlier and the target has an observed value in forecast/dist/predictions.csv. This uses the saved calendar dates, without independently validating publication timestamps. Exclude pending forecasts. Multiply each side of the original 90% interval by 1.20 around the unchanged point prediction, flooring the lower limit at zero.

Compare paired means for coverage (inclusive), width and interval score in millions of hours. Score equals width plus 20 times the distance outside the interval, zero penalty inside. Lower is better. Below 10 eligible weeks the verdict is inconclusive. Otherwise require coverage at least 90% and no lower than baseline, mean width at most 125% of baseline and strictly lower mean score. No rounding before testing. The minimum is a design choice. The events and misses were already examined, so this study cannot demonstrate out-of-sample performance.

Run python3 -m unittest discover -s experiments for fixture tests only. The production forecast, prospective register and model weights are outside the study write paths.
