# Forecast Investigator

Run once using the manual GitHub Actions workflow. Set OPENAI_API_KEY and TAVILY_API_KEY as repository Actions secrets. Each run makes up to 16 requests per provider. No retries. Artifacts on a public repository may be accessible to signed-in users. Use public chart inputs only. Do not rerun a partial batch without checking existing records.

The workflow reads chart data and the selected weeks only. It saves raw provider replies and case records including validation failures. Validation checks citation membership and disallows numbers in generated text. Review source support independently. No forecast code or weights are changed.
