"""Ask PreRun. Only references into a request-local snapshot cross the language boundary."""
import json
import os
import re

import requests

from . import lessons


def intent(question):
    q = question.strip().lower().rstrip("?.! ")
    match = re.fullmatch(r"why (?:is |does )?\$?([a-z0-9][a-z0-9.-]{0,14}) (?:passing|pass|qualify|qualified|on the pass list)", q)
    if match:
        return "why", match[1].upper()
    if re.search(r"\b(almost passed|near[ -]miss(?:es)?|barely missed)\b", q):
        return "miss", None
    if re.search(r"\blessons?\b", q):
        return "lessons", None
    if re.search(r"\b(closest|tightest|risks?)\b", q):
        return "risk", None
    raise ValueError("Choose a suggested question or ask why a ticker is passing.")


def snapshot(kind, ticker, latest, entries, report, distance, pct):
    data = dict(day=latest["run_date"] if latest else None, blocks={})
    blocks = data["blocks"]
    if not latest:
        data["summary"] = "Awaiting a completed screen."
    elif kind == "miss":
        samples = report["samples"]
        day = max((x["start"] for x in samples), default=None)
        data["summary"] = "Latest recorded first misses · historical, not current status" if day else "No recorded one-rule misses."
        if day:
            blocks["NearMissList"] = [[x["ticker"], x["rule"], day] for x in samples if x["start"] == day]
        blocks["WarningNote"] = "First measured miss per ticker and rule. Retained observations may cover only part of the universe."
    elif kind == "lessons":
        data["summary"] = "How did the pass basket compare?"
        blocks["LessonsSummary"] = [
            ["Rebalanced each screen", pct(report["basket"])],
            ["First passes held", pct(report["benchmark"])],
            ["Missing price pairs", str(report["skipped"])]]
        if report["summaries"]:
            blocks["CohortChart"] = list(report["counts"].items())
        blocks["WarningNote"] = "Simulated returns exclude fees. Missing pairs are omitted. Rule failures can overlap."
    else:
        def row(e, label):
            m = e["margins"][label]
            return [e["ticker"], label, m["side"] + " " + distance(m, True), distance(m)]

        if kind == "why":
            item = next((e for e in entries if e["ticker"] == ticker), None)
            data["summary"] = "No matching ticker on the pass list."
            if item:
                data["summary"] = item["ticker"] + " · passing in the ledger"
                if item["margins"]:
                    blocks["MarginTable"] = [row(item, k) for k in item["margins"]]
                if item["nearest"]:
                    data["focus"] = "Smallest scaled margin · " + item["nearest"]
        else:
            ranked = sorted((e for e in entries if e["nearest"]),
                            key=lambda e: e["margins"][e["nearest"]]["score"])
            data["summary"] = "Closest limits across passing tickers" if ranked else "No measured passing margins."
            if ranked:
                blocks["MarginTable"] = [row(e, e["nearest"]) for e in ranked]
        blocks["WarningNote"] = "Gap is distance to the displayed boundary. Closest uses scaled gaps across available metrics, not a forecast."
    return data


def programs(data):
    names = list(data["blocks"])
    for order in (names, names[::-1]) if len(names) > 1 else (names,):
        refs = [f"part{i}" for i in range(len(order))]
        for lead in (["summary", "focus"] if "focus" in data else ["summary"]):
            yield [f'root = InsightCard("{lead}", [{", ".join(refs)}])'] + [
                f'{ref} = {name}("bound")' for ref, name in zip(refs, order)]


def model_lines(key, kind, data, choices):
    # No user prose, company names, tickers or sector labels enter the prompt.
    metrics = {}
    for name, value in data["blocks"].items():
        metrics[name] = ([r[1:] for r in value] if name in ("MarginTable", "NearMissList") else value)
    prompt = dict(intent=kind, metrics=metrics, focus=data.get("focus"),
                  programs=["\n".join(c) for c in choices])
    with requests.post("https://api.openai.com/v1/chat/completions",
                       headers={"Authorization": "Bearer " + key},
                       json={"model": "gpt-4.1-mini", "stream": True, "max_completion_tokens": 180,
                             "messages": [{"role": "system", "content":
                                "Return exactly one supplied OpenUI Lang program verbatim. Choose the clearest explanation and order for the metrics. summary leads with the result, focus with the binding rule. No markdown."},
                                {"role": "user", "content": json.dumps(prompt)}]},
                       timeout=(4, 18), allow_redirects=False, stream=True) as response:
        response.raise_for_status()
        pending = ""
        for event in response.iter_lines(chunk_size=1):
            if event == b"data: [DONE]":
                if pending:
                    yield pending
                return
            if event.startswith(b"data: "):
                delta = json.loads(event[6:])["choices"][0]["delta"]
                pending += delta.get("content") or ""
                while "\n" in pending:
                    line, pending = pending.split("\n", 1)
                    yield line
        raise ValueError("Interrupted stream")


def stream(kind, data):
    def frame(**fields):
        return json.dumps(fields, allow_nan=False) + "\n"

    choices = list(programs(data))
    key = os.getenv("OPENAI_API_KEY", "").strip()
    use_ai = bool(key and len(choices) > 1 and len(json.dumps(data)) < 24000)
    yield frame(mode="OpenAI" if use_ai else "Local · deterministic", data=data)
    if use_ai:
        try:
            candidates = choices
            count = 0
            for line in model_lines(key, kind, data, choices):
                candidates = [c for c in candidates if count < len(c) and c[count] == line]
                if not candidates:
                    raise ValueError("Unapproved statement")
                yield frame(lang=line + "\n")
                count += 1
            if count != len(candidates[0]):
                raise ValueError("Incomplete")
            return
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError, AttributeError):
            yield frame(mode="Local · AI unavailable", reset=True)
    for line in choices[0]:
        yield frame(lang=line + "\n")
