# PactFlix

[Explore the dashboard](https://pactflix.shamsundar-vaishnavi.chatgpt.site/) · [Reproduce the forecast](forecast/) · [Eight-week register](forecast/dist/prospective.csv)

Independent project using public data. Not affiliated with Netflix.

PactFlix forecasts weekly viewing hours for the global English TV Top 10. The advertising simulator uses synthetic inventory. The [Forecast Investigator](https://pactflix.shamsundar-vaishnavi.chatgpt.site/investigate.html) serves saved GPT-4.1 mini responses from a [16-case LangGraph run](https://github.com/Vaiish/PactFlix/actions/runs/50941859314). All citations matched retrieved links. Four reports passed every automated check. Twelve were flagged for digits in prose, including dates or season numbers. Independent review of explanations and citation support is pending.

## Prospective test

For the eight Sundays from December 27, 2026 through February 14, 2027, the adaptive ensemble must beat both equal weights and a four-report moving average on paired mean absolute error. All eight outcomes are required. The earlier 49-week backtest informed model choices and may be optimistic.

The forecast directory preserves the original model package. Run the reproduction commands in that directory. The [snapshot](snapshot.txt) identifies the original downloadable bundle, whose local commit differs from the GitHub publication commit.
