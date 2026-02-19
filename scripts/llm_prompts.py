from __future__ import annotations

from textwrap import dedent


def build_parse_prompt(
    *, source_id: str, provider: str, released: str, table_focus: bool = False, inline_focus: bool = False
) -> str:
    table_focus_note = ""
    if table_focus:
        table_focus_note = dedent(
            """

            Table focus:
            - If the page includes tables, enumerate every row and column cell with numeric values.
            - Do not skip rows/columns or only extract the first few rows.
            """
        ).strip()
    inline_focus_note = ""
    if inline_focus:
        inline_focus_note = dedent(
            """

            Inline results focus:
            - Extract quantitative results reported in prose (e.g., percentages, trial counts, success rates).
            - Do not skip results just because they are not in a table or figure.
            - When results describe evaluation outcomes (including ranges), emit rows using the evaluation or
              challenge name as the benchmark; for ranges, emit separate rows for the lower and upper bound.
            - When results are expressed as ratios or counts out of totals (e.g., "2/5", "8 of 11"),
              include the full ratio in row_label (verbatim), and set value to the numerator.
            """
        ).strip()
    return dedent(
        f"""
        You are extracting benchmark evaluation results from a model/system card.
        The document source_id is "{source_id}", provider is "{provider}", released date is "{released}".

        Task:
        - Find every reported evaluation result (tables, figure captions with numeric scores, inline text).
        - Output a *long-format* JSON object with one row per (model, dataset, evaluation setting, metric).
        - Be exhaustive; include competitor models if they appear in tables.
        - The document content is provided in the attached PDF, text, or image parts.

        Output JSON schema (strict):
        {{
          "records": [
            {{
              "model_reported": "string",
              "benchmark": "string",
              "row_label": "string or null",
              "metric": "string or null",
              "elicitation_type": "string or null",
              "elicitation_shots": "number or null",
              "value": "number",
              "unit": "string or null",
              "page": "number or null",
              "table_ref": "string or null",
              "evidence_snippet": "string or null"
            }}
          ],
          "errors": ["string", ...]
        }}

        Field guidance:
        - model_reported: use the proper minimal identifier for the model as reported in the document.
          Drop release-status qualifiers that appear in parentheses or after commas.
          Keep true model variants or versions (e.g., "1.5 Pro", "002", "v2", "o1-preview") as part of the name.
        - benchmark: common-sense dataset name (e.g., "MMLU", "MMLU Pro", "SWE-Bench Verified").
        - row_label: evaluation setting details (e.g., "0-shot CoT", "5-shot", "pass@1", "EM", "F1").
        - metric: short metric name if present (e.g., "accuracy", "EM", "F1", "pass@1", "win rate").
        - elicitation_type: one of ["direct", "cot", "self-consistency", "tool-use", "agentic", "unknown"].
          Use "direct" for standard prompting without explicit CoT.
        - elicitation_shots: integer shot count when stated (e.g., 0, 3, 5), else null.
        - value: numeric value for the result (single best number).
        - unit: "%", "x", "sec", "min", "hr", "rating", or null.
        - page: best-effort page number for the result.
        - table_ref: table/figure label if visible (e.g., "Table 3", "Figure 7").
        - evidence_snippet: short verbatim snippet (<=25 words) that supports the extracted value.
          Prefer the local text around the number (table row text, figure caption phrase, or prose sentence fragment).
        - Use single-line strings only; escape quotes and do not include literal newlines.

        Rules:
        - Include each model x benchmark x evaluation setting row separately.
        - If a cell includes multiple metrics (e.g., "F1/EM"), emit separate rows for each metric.
        - Do not invent values; skip rows without numeric values.
        - Skip results reported only as deltas/relative changes unless an absolute score for that model
          can be recovered from the document (e.g., baseline and delta both provided).
        - Prefer short, consistent benchmark names. Do not merge distinct dataset variants
          (e.g., "MMLU" vs "MMLU Pro" are different benchmarks).
        - Keep the JSON strictly valid (no markdown, no trailing commas).
        {table_focus_note}
        {inline_focus_note}
        """
    ).strip()


def build_join_prompt() -> str:
    return dedent(
        """
        You are normalizing benchmark names and evaluation settings for join keys.
        Input items are provided as JSON:
        {"items": [{"id": "...", "benchmark": "...", "row_label": "...", "unit": "..."}]}
        Preserve each input id in the output mapping.

        For each input item, produce:
        - dataset_base: canonical base dataset name (e.g., "MMLU", "SWE-Bench")
        - dataset_variant: variant or sub-benchmark (e.g., "Pro", "Redux", "Verified", "Diamond"), or null
        - elicitation_type: ["direct", "cot", "self-consistency", "tool-use", "agentic", "unknown"]
        - elicitation_shots: integer shot count if specified, else null
        - metric: short metric name if specified (e.g., "accuracy", "EM", "F1", "pass@1", "win rate"), else null
        - dataset_key: join key for dataset identity (dataset_base + variant)
        - eval_key: join key for dataset + elicitation_type (ignore shot count)

        Join rules:
        - Join across shot counts for the same elicitation_type (e.g., MMLU 3-shot and MMLU 5-shot -> same eval_key).
        - Do NOT join across dataset variants (e.g., MMLU vs MMLU Pro are different dataset_key).
        - Keep "MMLU Pro", "MMLU-Redux", "SWE-Bench Verified", "GPQA Diamond" as variants.
        - If elicitation_type is unclear, use "unknown" (still produce dataset_key).
        - Normalize punctuation/parentheses so equivalent names join:
          - Treat "Bird-SQL Dev" and "Bird-SQL (Dev)" as dataset_base="Bird-SQL", dataset_variant="Dev".
          - Treat "MRCR 1M" and "MRCR (1M)" as dataset_base="MRCR", dataset_variant="1M".
          - Treat "Global MMLU Lite" and "Global MMLU (Lite)" as dataset_base="Global MMLU", dataset_variant="Lite".
          - Treat "EgoSchema test" and "EgoSchema (test)" as dataset_base="EgoSchema", dataset_variant="test".
          - Treat "CoVoST2 21 lang" and "CoVoST2 (21 lang)" as dataset_base="CoVoST2", dataset_variant="21 lang".
        - Normalize spacing: collapse multiple spaces; remove surrounding punctuation in dataset_base/variant.

        Output JSON schema:
        {{
          "mappings": [
            {{
              "id": "string",
              "dataset_base": "string",
              "dataset_variant": "string or null",
              "elicitation_type": "string",
              "elicitation_shots": "number or null",
              "metric": "string or null",
              "dataset_key": "string",
              "eval_key": "string"
            }}
          ]
        }}

        Output strictly valid JSON only.
        """
    ).strip()


def build_normalize_prompt(*, kind: str) -> str:
    kind = (kind or "").lower()
    if kind not in {"model", "benchmark", "row_label"}:
        raise ValueError(f"Unsupported normalize kind: {kind}")

    if kind == "model":
        guidance = """
        You are normalizing model names taken from table rows/columns.
        Keep true variants and versions (e.g., "2.5 Pro", "Preview 05-06", "Experimental 03-25").
        Normalize casing and punctuation, and drop trailing footnote markers appended to tokens.
        Do not invent new model names; if unsure, return a cleaned version of the input.
        """
        input_schema = '{"items": [{"id": "...", "text": "..."}]}'
    elif kind == "benchmark":
        guidance = """
        You are normalizing benchmark/dataset names.
        Preserve real variants (e.g., "GPQA (Diamond)", "MMLU-Pro", "SWE-Bench Verified").
        Normalize spacing/punctuation (e.g., "BIG-Bench Hard" -> "BIG-Bench-Hard").
        Do not invent new benchmarks; if unsure, return a cleaned version of the input.
        """
        input_schema = '{"items": [{"id": "...", "text": "..."}]}'
    else:
        guidance = """
        You are normalizing evaluation row labels (settings/metrics).
        Keep substantive settings (shots, CoT, pass@k, EM/F1, "2/5", "8 of 11").
        Drop generic category headers that just describe the benchmark (e.g., "General reasoning",
        "Mathematical problem solving") by returning null.
        Do not invent new labels; if unsure, return a cleaned version of the input.
        """
        input_schema = '{"items": [{"id": "...", "text": "..."}]}'

    return dedent(
        f"""
        {guidance}

        Input JSON schema:
        {input_schema}

        Output JSON schema:
        {{
          "mappings": [
            {{
              "id": "string",
              "normalized": "string or null"
            }}
          ]
        }}

        Output strictly valid JSON only.
        """
    ).strip()
